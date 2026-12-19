"""Collect Gufo timings, keeping warmups and all measured samples."""

import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

root, mode = Path(sys.argv[1]), sys.argv[2]
cases = json.loads((root / "cases.json").read_text())
out = root / mode / "requests.jsonl"


def request(case, run, messages=None):
    chat = case["Chat"]
    data = {
        "model": "qwen4-35b-a3b",
        "temperature": 0,
        "max_tokens": case["Limit"],
        "stream": True,
        "cache_prompt": messages is not None or case["Name"].startswith("extend-"),
        "stream_options": {"include_usage": True},
    }
    if chat:
        data.update(
            messages=messages or [{"role": "user", "content": case["Text"]}],
            reasoning_effort="off",
        )
    else:
        data["prompt"] = case["Text"]
    path = "chat/completions" if chat else "completions"
    req = urllib.request.Request(
        "http://127.0.0.1:8732/v1/" + path,
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic_ns()
    pieces, timestamps = [], []
    timing = usage = None
    with urllib.request.urlopen(req, timeout=7200 if mode == "scale" else 180) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if event.get("timings"):
                timing = event["timings"]
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                text = (
                    choice.get("delta", {}).get("content") if chat else choice["text"]
                )
                if text:
                    timestamps.append((time.monotonic_ns() - start) / 1e6)
                    pieces.append(text)
        else:
            raise ValueError("truncated SSE")
    if not timing or not usage or not timestamps:
        raise ValueError((case["Name"], timing, usage))
    if not data["cache_prompt"] and (
        usage["prompt_tokens"] != case["Input"] or timing["cache_n"]
    ):
        raise ValueError((case["Name"], case["Input"], usage))
    if mode in ("off", "batch") and timing["draft_n"]:
        raise ValueError("unexpected speculation")
    timing.pop("component_cache", None)
    return dict(
        name=case["Name"],
        run=run,
        input=usage["prompt_tokens"],
        output=usage["completion_tokens"],
        text="".join(pieces),
        first_ms=timestamps[0],
        decode_ms=timestamps[-1] - timestamps[0],
        timestamps=timestamps,
        **timing,
    )


def dialogue(project, run):
    name = f"{project}-{run}"
    messages = [
        {
            "role": "user",
            "content": f"Remember this project name for the next question: {name}. Reply only with OK.",
        }
    ]
    case = {"Chat": True, "Limit": 48, "Name": project + "-first"}
    first = request(case, run, messages)
    messages.extend(
        [
            {"role": "assistant", "content": first["text"]},
            {
                "role": "user",
                "content": "What project name did I just give you? Reply with only the name.",
            },
        ]
    )
    case["Name"] = project + "-follow"
    second = request(case, run, messages)
    if name not in second["text"]:
        raise ValueError(second)
    return [first, second]


def record(row):
    print(json.dumps(row, ensure_ascii=False), file=f)


# Resume only complete requests. Cached chains are always replayed as a unit.
seen = set()
if out.exists():
    for line in out.read_text().splitlines():
        item = json.loads(line)
        seen.add((item["name"], item["run"]))


def store(row):
    key = row["name"], row["run"]
    if key not in seen:
        record(row)
        seen.add(key)


with out.open("a", buffering=1) as f:
    if mode == "scale":
        for case in cases:
            print(case["Name"], flush=True)
            row = request(case, int(case["Input"] > 4096))
            store(row)
            print(json.dumps(row), flush=True)
    elif mode == "batch":
        group = [c for c in cases if c["Name"].startswith("batch-")]
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            for run in range(4):
                for size in [1, 2, 4, 8] if run % 2 else [8, 4, 2, 1]:
                    start = time.monotonic_ns()
                    jobs = [pool.submit(request, c, run) for c in group[:size]]
                    rows = [job.result() for job in jobs]
                    elapsed = (time.monotonic_ns() - start) / 1e6
                    for row in rows:
                        row["name"] = str(size) + "-" + row["name"]
                        store(dict(row, batch_ms=elapsed))
    else:
        for case in cases:
            key = case["Name"]
            if key.startswith(("batch-", "extend-")):
                continue
            if mode == "dflash2" and key not in (
                "stage-4",
                "decode-128",
                "decode-256",
                "math",
                "zh",
                "code",
            ):
                continue
            if mode == "mtp" and case["Limit"] == 1:
                continue
            for i in range(case["Runs"] + 1):
                if (key, i) not in seen:
                    print(mode, key, i, flush=True)
                    store(request(case, i))
    if mode not in ("dflash2", "scale"):
        projects = ["Orion", "Vega"] if mode == "batch" else ["Orion"]
        with concurrent.futures.ThreadPoolExecutor(len(projects)) as pool:
            for i in range(4):
                if all((p + "-follow", i) in seen for p in projects):
                    continue
                jobs = [pool.submit(dialogue, project, i) for project in projects]
                for job in jobs:
                    for row in job.result():
                        store(row)
    if mode in ("off", "mtp"):
        for case in cases:
            if case["Name"].startswith("extend-"):
                store(request(case, 1))
