"""Archive raw samples, recompute medians and compare paired scenarios."""

import collections
import csv
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
archive = root / "results"
archive.mkdir(exist_ok=True)
single = sys.argv[2:] == ["--single"]
modes = ("mtp",) if single else ("off", "mtp", "batch", "dflash2")
cases = json.loads((root / "cases.json").read_text())
measurements = collections.defaultdict(list)
groups = collections.defaultdict(list)
raw = []
for mode in modes:
    for engine in ("gufo", "perch"):
        path = (
            root / mode / "requests.jsonl"
            if engine == "gufo"
            else root / f"perch-{mode}.jsonl"
        )
        seen = set()
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (r["name"], r["run"])
            if key in seen or not r["output"] or r["draft_n_accepted"] > r["draft_n"]:
                raise ValueError((path, key))
            seen.add(key)
            raw.append(dict(engine=engine, mode=mode, **r))
            if not r["run"]:
                continue
            if r["cache_n"] and not r["name"].startswith(("extend-", "Orion", "Vega")):
                raise ValueError(("unexpected cache hit", path, key))
            measurements[mode, r["name"], engine].append(r)
            if "batch_ms" in r:
                groups[int(r["name"].split("-")[0]), r["run"], engine].append(r)


def save(name, rows):
    with (archive / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def median(rows, field):
    return round(statistics.median(r[field] for r in rows), 3)


def speed(rows):
    if any(r["output"] <= 1 or r["decode_ms"] <= 0 for r in rows):
        return None
    return round(
        statistics.median((r["output"] - 1) * 1000 / r["decode_ms"] for r in rows), 3
    )


def percent(a, b):
    return round(100 * (a / b - 1), 2) if a and b else None


def acceptance(rows):
    total = sum(r["draft_n"] for r in rows)
    return (
        round(100 * sum(r["draft_n_accepted"] for r in rows) / total, 2)
        if total
        else None
    )


def stable(rows, key):
    return len({r[key] for r in rows}) == 1


def samples(mode, name, engine, runs):
    rows = measurements[mode, name, engine]
    if sorted(r["run"] for r in rows) != list(range(1, runs + 1)):
        raise ValueError(("incomplete scenario", mode, name, engine, len(rows), runs))
    return rows


summary = []
for mode in modes:
    expected = {}
    if mode == "batch":
        expected.update(
            {f"{size}-batch-{i}": 3 for size in (1, 2, 4, 8) for i in range(size)}
        )
    else:
        for c in cases:
            name = c["Name"]
            if name.startswith("batch-") or (
                mode == "mtp" and c["Limit"] == 1 and not name.startswith("extend-")
            ):
                continue
            if mode == "dflash2" and name not in (
                "stage-4",
                "decode-128",
                "decode-256",
                "math",
                "zh",
                "code",
            ):
                continue
            expected[name] = c["Runs"]
    if mode != "dflash2":
        for p in ["Orion", "Vega"] if mode == "batch" else ["Orion"]:
            expected.update({p + "-first": 3, p + "-follow": 3})
    for name, runs in expected.items():
        g, p = (samples(mode, name, engine, runs) for engine in ("gufo", "perch"))
        same_input = stable(g + p, "input")
        same_length = stable(g + p, "output")
        same_cache = stable(g + p, "cache_n")
        row = {
            "mode": mode,
            "case": name,
            "runs": runs,
            "same_text": {r["run"]: r["text"] for r in g}
            == {r["run"]: r["text"] for r in p},
            "same_length": same_length,
            "same_cache": same_cache,
        }
        for engine, rows in [("gufo", g), ("perch", p)]:
            for field in (
                "input",
                "output",
                "cache_n",
                "prompt_ms",
                "first_ms",
                "decode_ms",
                "draft_n",
                "draft_n_accepted",
            ):
                row[engine + "_" + field] = median(rows, field)
            row[engine + "_decode_tps"] = speed(rows)
            row[engine + "_min_prompt_ms"] = round(min(r["prompt_ms"] for r in rows), 3)
            row[engine + "_max_prompt_ms"] = round(max(r["prompt_ms"] for r in rows), 3)
            row[engine + "_accept_pct"] = acceptance(rows)
            row[engine + "_prefill_tps"] = (
                round(
                    statistics.median(
                        (r["input"] - r["cache_n"]) * 1000 / r["prompt_ms"]
                        for r in rows
                    ),
                    2,
                )
                if all(r["prompt_ms"] for r in rows)
                else None
            )
        row["prefill_overhead_pct"] = (
            percent(row["perch_prompt_ms"], row["gufo_prompt_ms"])
            if same_input and same_cache
            else None
        )
        row["decode_tps_delta_pct"] = (
            percent(speed(p), speed(g)) if same_input and same_length else None
        )
        summary.append(row)

batch = []
for size in (() if single else (1, 2, 4, 8)):
    row = {"concurrency": size}
    for engine in ("gufo", "perch"):
        times, rates = [], []
        for run in range(1, 4):
            rows = groups[size, run, engine]
            if len(rows) != size or not stable(rows, "batch_ms"):
                raise ValueError(("incomplete batch", size, run, engine))
            times.append(rows[0]["batch_ms"])
            rates.append(1000 * sum(r["output"] for r in rows) / times[-1])
        row[engine + "_wall_ms"] = round(statistics.median(times), 3)
        row[engine + "_output_tps"] = round(statistics.median(rates), 3)
    batch.append(row)

save("comparison.csv", summary)
if batch:
    save("batch.csv", batch)
for name, data in [
    ("cases", json.dumps(cases, ensure_ascii=False)),
    ("requests", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw)),
]:
    (
        archive / (name + ".json.gz" if name == "cases" else name + ".jsonl.gz")
    ).write_bytes(gzip.compress(data.encode(), mtime=0))
for name in (
    "gufo-kernels.csv",
    "perch-kernels.csv",
    "manifest.txt",
    "perch-kernel.txt",
):
    if single and name.endswith("-kernels.csv"):
        continue
    (archive / name).write_bytes((root / name).read_bytes())
with (archive / "manifest.txt").open("a") as f:
    for mode in modes:
        print(mode, (root / mode / "image.txt").read_text().strip(), file=f)
        for line in (root / mode / "server.log").read_text().splitlines():
            if "event=load_completed" in line:
                print(line, file=f)
    for file in sorted(archive.glob("*.gz")):
        print(hashlib.sha256(file.read_bytes()).hexdigest(), file.name, file=f)
print(len(raw), "samples including warmups,", len(summary), "paired cases in", archive)
