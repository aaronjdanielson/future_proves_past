"""Compare the files the paper's run writes with the submitted versions (D-155, 2026-11-30).

    python3 replication/compare_outputs.py --check replication/PAPER_OUTPUTS.sha256 [--strict-figures]
    python3 replication/compare_outputs.py --write replication/PAPER_OUTPUTS.sha256 --paths <file with one path per line>

PAPER_OUTPUTS.sha256 holds the SHA-256 of every generated file of the submitted paper: the two manuscripts (whose generated
blocks the run rewrites), the tables and text blocks they input, the numbers files, the figures, and the compiled PDFs. Text files must match
byte for byte. Figures (PDF and PNG) and the compiled PDFs are reproducible on the same software (SOURCE_DATE_EPOCH fixes their
dates); on another machine, font rendering and library versions can move pixels without changing any number, so a figure or PDF
difference is reported, and is an error only with --strict-figures.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(manifest: Path, strict_figures: bool) -> int:
    bad_text, bad_fig, ok = [], [], 0
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        h, rel = line.split(None, 1)
        p = ROOT / rel
        if not p.exists():
            bad_text.append(f"missing  {rel}"); continue
        if sha(p) == h:
            ok += 1
        elif p.suffix in (".png", ".pdf"):
            bad_fig.append(f"differs  {rel}")
        else:
            bad_text.append(f"differs  {rel}")
    print(f"   {ok} generated files identical to the submitted paper")
    for m in bad_text:
        print("   ERROR", m)
    for m in bad_fig:
        print("   " + ("ERROR " if strict_figures else "note  ") + m)
    if bad_fig and not strict_figures:
        print("   figures and PDFs can differ across matplotlib, font and TeX versions; every number in them is asserted by its generator")
    return 1 if bad_text or (strict_figures and bad_fig) else 0


def write(manifest: Path, paths: Path):
    rels = sorted({l.strip() for l in paths.read_text().splitlines() if l.strip()})
    lines = ["# SHA-256 of every file the paper's run writes, as submitted (replication/run_paper.sh step 5)"]
    for rel in rels:
        p = ROOT / rel
        assert p.is_file(), f"{rel} does not exist"
        lines.append(f"{sha(p)}  {rel}")
    manifest.write_text("\n".join(lines) + "\n"); print(f"wrote {manifest}: {len(rels)} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check"); ap.add_argument("--write"); ap.add_argument("--paths"); ap.add_argument("--strict-figures", action="store_true")
    a = ap.parse_args()
    if a.write:
        write(Path(a.write), Path(a.paths)); return
    sys.exit(check(Path(a.check), a.strict_figures))


if __name__ == "__main__":
    main()
