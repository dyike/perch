"""Report only complete Qwen4 35B prefill intervals, excluding warmup and cache copies."""
import csv
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

out = Path(sys.argv[1])
interval = []
passes = []
for line in (out / "server.log").read_text().splitlines():
    if line.startswith("GPU,"):
        _, stream, x, y, ms, symbol = line.split(",", 5)
        # HIP returns Itanium C++ symbols. Keep the full name for unrecognized kernels.
        name = symbol
        for match in re.finditer(r"(?=(\d+)([A-Za-z_][A-Za-z_0-9]*?Kernel)(?:I|E))", symbol):
            if int(match[1]) == len(match[2]):
                name = match[2]
                break
        interval.append((stream, name, float(ms)))
    elif line.startswith("ENDGPU,"):
        queues = [q for q, k, _ in interval if k == "RoutedPairF16Kernel"]
        if queues:
            if len(interval) != int(line.split(",")[1]) or (passes and len(queues) != 40) or len(set(queues)) != 1:
                raise SystemExit("incomplete Gufo expert trace")
            totals, counts = Counter(), Counter()
            for queue, kernel, ms in interval:
                if ms < 0:
                    raise SystemExit("HIP event timing failed")
                key = ("main" if queue == queues[0] else "other", kernel)
                totals[key] += ms
                counts[key] += 1
            if passes and counts["main", "RoutedDownF16Kernel"] != 40:
                raise SystemExit("missing Down calls")
            passes.append((totals, counts))
        interval.clear()

if len(passes) != 4:
    raise SystemExit(f"expected warmup and three passes, found {len(passes)}")
with (out / "kernels.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["input", "run", "stream", "kernel", "calls", "elapsed_ms"])
    for run, (totals, counts) in enumerate(passes[1:], 1):
        for key, ms in totals.most_common():
            writer.writerow([4096, run, *key, counts[key], f"{ms:.3f}"])
for kernel in ("RoutedPairF16Kernel", "RoutedDownF16Kernel", "HcCombineMoeF16Kernel"):
    times = [t["main", kernel] for t, _ in passes[1:]]
    print(f"{kernel:28} {statistics.median(times):8.3f} ms")
