"""Check the immutable scientific input to each software run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

# The research checkout's pinned sources besides config/protocol.json (the paper source named in the protocol, the
# implementation plan, the decision log). They are not part of the public repository, so a fresh clone lacks them.
RESEARCH_FILES = ("IMPLEMENTATION_PLAN.md", "DECISIONS.md")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def missing_specification_files(project: str | Path) -> list[str]:
    """The pinned files absent from ``project`` (relative paths); empty in the research checkout."""
    root = Path(project).resolve()
    protocol_path = root / "config/protocol.json"
    if not protocol_path.is_file():
        return ["config/protocol.json"]
    source = json.loads(protocol_path.read_text())["specification"]["source"]
    return [name for name in (source, *RESEARCH_FILES) if not (root / name).is_file()]


def verify_specification(project: str | Path, *, allow_missing: bool = False) -> dict:
    """Fail if source, active plan, or active decision pin disagrees.

    ``allow_missing`` (review 2026-11-27, finding 7): when the pinned research files are absent — a fresh public clone
    or an installed package — return a record saying the verification was skipped and which files were missing instead
    of failing, so commands that do not depend on them (smoke, training, reports) still run. Files that are present are
    always verified in full: a present source that disagrees with its pin fails either way."""
    root = Path(project).resolve()
    missing = missing_specification_files(root)
    if missing and allow_missing:
        protocol_path = root / "config/protocol.json"
        record = {"verified": False, "skipped": True, "missing": missing,
                  "reason": "pinned research files absent (public checkout or installed package); full verification needs the research checkout"}
        if protocol_path.is_file():
            spec = json.loads(protocol_path.read_text())["specification"]
            record.update({"revision": spec["revision"], "decision": spec["decision"], "pinned_paper_sha256": spec["sha256"],
                           "protocol_sha256": sha256_file(protocol_path)})
            paper_path = (root / spec["source"]).resolve()
            if paper_path.is_file():          # whatever is present is still checked against its pin
                if not paper_path.is_relative_to(root):
                    raise ValueError("Specification source must be inside the project")
                actual = sha256_file(paper_path)
                if actual != spec["sha256"]:
                    raise ValueError("Paper source hash disagrees with config/protocol.json")
                if (root / "IMPLEMENTATION_PLAN.md").is_file() and actual not in (root / "IMPLEMENTATION_PLAN.md").read_text():
                    raise ValueError("Implementation plan does not contain the current source pin")
                record["paper_sha256"] = actual
        return record
    protocol_path = root / "config/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    spec = protocol["specification"]
    paper_path = (root / spec["source"]).resolve()
    if not paper_path.is_relative_to(root):
        raise ValueError("Specification source must be inside the project")
    actual = sha256_file(paper_path)
    if actual != spec["sha256"]:
        raise ValueError("Paper source hash disagrees with config/protocol.json")
    if actual not in (root / "IMPLEMENTATION_PLAN.md").read_text():
        raise ValueError("Implementation plan does not contain the current source pin")
    decisions = (root / "DECISIONS.md").read_text()
    marker = f"## {spec['decision']} "
    if marker not in decisions:
        raise ValueError("Current specification decision is absent")
    current = decisions.split(marker, 1)[1].split("\n## ", 1)[0]
    if actual not in current:
        raise ValueError("Current decision does not pin the actual paper source")
    return {
        "revision": spec["revision"],
        "paper_sha256": actual,
        "protocol_sha256": sha256_file(protocol_path),
        "decision": spec["decision"],
        "verified": True,
    }
