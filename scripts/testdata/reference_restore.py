"""Rehydrate only Gufo samples in a fresh run directory for Perch retests."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

archive, root = map(Path, sys.argv[1:])
manifest = (archive / "manifest.txt").read_text()
for name in ("cases.json.gz", "requests.jsonl.gz"):
    if (
        hashlib.sha256((archive / name).read_bytes()).hexdigest() + " " + name
        not in manifest
    ):
        raise SystemExit(f"Archived {name} checksum mismatch")
cases = json.loads(gzip.decompress((archive / "cases.json.gz").read_bytes()))
if cases != json.loads((root / "cases.json").read_text()):
    raise SystemExit(
        "Prompts or test parameters have changed. Rebuild the Gufo baseline."
    )
for line in (root / "manifest.txt").read_text().splitlines():
    if ".gguf" in line and line.split()[0] not in manifest:
        raise SystemExit("Model hash differs from the Gufo baseline.")
(root / "gufo-kernels.csv").write_bytes((archive / "gufo-kernels.csv").read_bytes())
samples = gzip.decompress((archive / "requests.jsonl.gz").read_bytes()).splitlines()
for mode in ("off", "mtp", "batch", "dflash2"):
    d = root / mode
    d.mkdir()
    image = next(
        line.split(" ", 1)[1]
        for line in manifest.splitlines()
        if line.startswith(mode + " ")
    )
    (d / "image.txt").write_text(image + "\n")
    (d / "server.log").write_text("")
    with (d / "requests.jsonl").open("w") as out:
        for line in samples:
            r = json.loads(line)
            if r.pop("engine") == "gufo" and r.pop("mode") == mode:
                print(json.dumps(r, ensure_ascii=False), file=out)
with (root / "manifest.txt").open("a") as out:
    print("Reused Gufo baseline from", manifest.splitlines()[0], file=out)
