"""Compare warmed single-request MTP runs against the frozen Gufo samples."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])


def read(path):
    cases = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if not r["run"]:
            continue
        runs = cases[r["name"]]
        if r["run"] in runs or not 0 <= r["draft_n_accepted"] <= r["draft_n"]:
            raise ValueError((path, r["name"], r["run"]))
        runs[r["run"]] = r
    return cases


def speed(rows):
    if any(r["output"] <= 1 for r in rows):
        return ""
    return round(median(1000 * (r["output"] - 1) / r["decode_ms"] for r in rows), 2)


gufo = read(root / "mtp/requests.jsonl")
perch = read(root / "perch-mtp.jsonl")
if not gufo or gufo.keys() != perch.keys():
    raise ValueError("MTP case mismatch")
results = []
for name, runs in gufo.items():
    if runs.keys() != perch[name].keys():
        raise ValueError(("run mismatch", name))
    g = list(runs.values())
    p = [perch[name][i] for i in runs]
    if any(x["input"] != y["input"] for x, y in zip(g, p)):
        raise ValueError(("input mismatch", name))
    record = dict(case=name, runs=len(g), input=g[0]["input"],
                  same_text=all(x["text"] == y["text"] for x, y in zip(g, p)))
    for engine, rows in (("gufo", g), ("perch", p)):
        for key in ("output", "draft_n_accepted", "draft_n"):
            record[engine + "_" + key] = median(r[key] for r in rows)
        record[engine + "_tps"] = speed(rows)
    work = []
    widths = []
    for r in p:
        hist = r["verify_widths"]
        n = sum(i * k for i, k in enumerate(hist))
        if n != r["draft_n"]:
            raise ValueError(("invalid verification histogram", name, r["run"]))
        work.append(n + sum(hist))
        widths.extend(i + 1 for i, k in enumerate(hist) if k)
    elapsed = sum(r["verify_ms"] for r in p)
    record.update(max_rows=max(widths, default=0), verify_rows=median(work),
                  verify_ms=round(median(r["verify_ms"] for r in p), 3),
                  rows_per_s=round(1000 * sum(work) / elapsed, 2) if elapsed else "")
    results.append(record)

with (root / "mtp-alignment.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
print((root / "mtp-alignment.csv").read_text())
