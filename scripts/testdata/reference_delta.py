"""Compare two Perch runs on the same prompts and Gufo samples."""

import csv
import gzip
import json
import statistics
import sys
from pathlib import Path


def read(path):
    with gzip.open(path / "requests.jsonl.gz") as stream:
        rows = {}
        for r in map(json.loads, stream):
            if r["run"]:
                key = r["mode"], r["name"], r["run"]
                rows.setdefault(key, {})[r["engine"]] = r
        return rows


def stats(rows):
    result = {}
    for field in (
        "prompt_ms", "first_ms", "draft_n", "draft_n_accepted", "copied",
        "draft_ms", "verify_ms", "restores", "restore_ms",
    ):
        result[field] = round(statistics.median(r[field] for r in rows), 3)
    result["decode_tps"] = None
    if all(r["output"] > 1 and r["decode_ms"] > 0 for r in rows):
        result["decode_tps"] = round(statistics.median(
            (r["output"] - 1) * 1000 / r["decode_ms"] for r in rows
        ), 3)
    return result


def compare(before, after):
    if json.loads(gzip.decompress((before / "cases.json.gz").read_bytes())) != json.loads(
        gzip.decompress((after / "cases.json.gz").read_bytes())
    ):
        raise ValueError("Prompts or run parameters differ")
    old, new = read(before), read(after)
    if old.keys() != new.keys():
        raise ValueError("Different sample sets")
    pairs = {}
    for key, sample in new.items():
        if old[key]["gufo"] != sample["gufo"]:
            raise ValueError(f"{key}: expected --reuse-gufo")
        a, b = old[key]["perch"], sample["perch"]
        if a["input"] != b["input"]:
            raise ValueError(f"{key}: different input lengths")
        pairs.setdefault(key[:2], []).append((a, b))

    for (mode, name), samples in pairs.items():
        row = {"mode": mode, "case": name, "runs": len(samples)}
        for field in ("text", "output", "cache_n"):
            row["same_" + field] = all(a[field] == b[field] for a, b in samples)
        for label, group in zip(("before_", "after_"), zip(*samples)):
            row.update({label + k: v for k, v in stats(group).items()})
        yield row


if __name__ == "__main__":
    before, after = map(Path, sys.argv[1:])
    data = list(compare(before, after))
    with (after / "perch-delta.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(len(data), "cases,", sum(not r["same_text"] for r in data), "with changed text")
