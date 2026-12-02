"""Build the paper's release asset (D-155, 2026-11-30): the input files of replication/run_paper.sh, nothing from the data hub
and none of the model tables.

    WRITE_MANIFEST=1 SKIP_ASSET_CHECK=1 sh replication/run_paper.sh     # authors: a guarded run in the working copy
    python3 replication/build_release.py                                 # then this

The file list comes from the guard's log of that run (replication/logs/files_opened.log): every file the run read inside the
repository, minus the files it wrote, the code and the manuscripts (which are in git). Provenance files of the forecast runs are
shipped trimmed to their issue date and content hashes (the scripts read only the date; machine paths and the hub's fingerprints
stay out of the release).

Writes
  replication/dist/fpp_paper_inputs_v22.zip   the release asset, reproducible byte for byte (fixed dates, sorted entries); it
                                              unpacks into the repository root and contains replication/SHA256SUMS_PAPER, the
                                              per-file checksums that run_paper.sh step 1 verifies
  replication/RELEASE_PAPER.sha256            the zip's own checksum (in git), to verify a download
  replication/RELEASE_FILES_PAPER.txt         the list of shipped files, with sizes
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "replication/logs/files_opened.log"
DIST = ROOT / "replication/dist"
ZIP = DIST / "fpp_paper_inputs_v22.zip"
KEEP_PROVENANCE = ("created", "forecast_json_sha256", "checkpoint_sha256", "script_sha256", "players_csv_sha256",
                   "bios_snapshot_sha256", "upstream_content_sha256")
STAMP = (2025, 11, 30, 0, 0, 0)


def is_code(rel: str) -> bool:
    return (rel.endswith(".py") or rel.startswith("replication/")
            or (rel.startswith("conference_paper/") and rel.count("/") == 1 and rel.endswith(".tex")))


def release_files() -> list[str]:
    lines = LOG.read_text().splitlines()
    assert not [l for l in lines if l.startswith("BLOCKED")], "the guarded run refused a read; fix that before building"
    reads = {l[2:] for l in lines if l.startswith("R ") and not l.endswith("/")}
    writes = {l[2:] for l in lines if l.startswith("W ")}
    # outputs the run writes outside Python (pdflatex's PDFs) are read by compare_outputs.py; they are not inputs
    outputs = {l.split(None, 1)[1] for l in (ROOT / "replication/PAPER_OUTPUTS.sha256").read_text().splitlines() if l and not l.startswith("#")}
    keep = sorted(r for r in reads - writes - outputs
                  if not is_code(r) and "__pycache__" not in r and not r.endswith(".pyc") and (ROOT / r).is_file())
    assert keep, "no input files found in the guard's log"
    assert not [r for r in keep if r.startswith(("cache/tables", "cache/snapshots", "data/snapshots"))], "model tables or snapshots in the list"
    assert not [r for r in keep if r.endswith((".pdf", ".png", ".aux", ".log"))], "an output or LaTeX file in the list"
    return keep


def content(rel: str) -> bytes:
    p = ROOT / rel
    if rel.endswith(".provenance.json"):
        j = json.loads(p.read_text())
        t = {k: j[k] for k in KEEP_PROVENANCE if k in j}
        t["trimmed"] = "public copy: issue date and content hashes only; machine paths and data-hub fingerprints removed"
        return (json.dumps(t, indent=1) + "\n").encode()
    return p.read_bytes()


def main():
    files = release_files()
    DIST.mkdir(parents=True, exist_ok=True)
    blobs = {rel: content(rel) for rel in files}
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {rel}\n" for rel, b in blobs.items())
    blobs["replication/SHA256SUMS_PAPER"] = sums.encode()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in sorted(blobs):
            info = zipfile.ZipInfo(rel, date_time=STAMP); info.external_attr = 0o644 << 16; info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, blobs[rel])
    h = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    (ROOT / "replication/RELEASE_PAPER.sha256").write_text(f"{h}  replication/dist/{ZIP.name}\n")
    (ROOT / "replication/RELEASE_FILES_PAPER.txt").write_text(
        "# files in replication/dist/fpp_paper_inputs_v22.zip (bytes, path); provenance files are trimmed copies\n"
        + "".join(f"{len(blobs[r]):>11}  {r}\n" for r in sorted(blobs)))
    tot = sum(len(b) for b in blobs.values())
    print(f"wrote {ZIP.relative_to(ROOT)}: {len(blobs)} files, {tot / 1e6:.1f} MB unpacked, {ZIP.stat().st_size / 1e6:.1f} MB zipped; sha256 {h[:16]}…")


if __name__ == "__main__":
    main()
