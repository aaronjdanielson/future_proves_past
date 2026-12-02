"""Replication guard (D-155, 2026-11-30): loaded by every Python process the paper's run starts (run_paper.sh puts this folder
first on PYTHONPATH when FPP_GUARD=1). It proves the run reads only the release's files.

  * Any open, listing or SQLite connection outside the copy (FPP_GUARD_ROOT) is refused, apart from the Python installation,
    fonts and temporary folders. The data hub is therefore unreachable even on a machine that has it.
  * Every file opened inside the copy is logged to FPP_GUARD_LOG ("R path", "W path", "BLOCKED path").

Nothing here changes what a generator computes; a refused read raises PermissionError and stops the step.
"""
from __future__ import annotations

import os
import site
import sys


def _chain():
    """Run the sitecustomize this file shadows (a Homebrew or distribution Python keeps one that sets up site-packages)."""
    import importlib.machinery
    here = os.path.dirname(os.path.realpath(__file__))
    rest = [p for p in sys.path if os.path.realpath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec and spec.origin and os.path.realpath(spec.origin) != os.path.realpath(__file__):
        code = compile(open(spec.origin, "rb").read(), spec.origin, "exec")
        exec(code, {"__name__": "sitecustomize", "__file__": spec.origin})


_chain()
_ROOT = os.environ.get("FPP_GUARD_ROOT")
if _ROOT:
    _ROOT = os.path.realpath(_ROOT)
    _LOG = os.environ.get("FPP_GUARD_LOG")
    _AUDIT = os.environ.get("FPP_GUARD_MODE") == "audit"
    import fnmatch
    # paths inside the repository that the release does not ship (FPP_GUARD_DENY, colon-separated prefixes), with the
    # shipped exceptions (FPP_GUARD_EXCEPT, colon-separated globs): run_paper.sh denies cache/ except the per-player scores
    _DENY = [d for d in os.environ.get("FPP_GUARD_DENY", "").split(":") if d]
    _EXCEPT = [g for g in os.environ.get("FPP_GUARD_EXCEPT", "").split(":") if g]
    _fd = os.open(_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644) if _LOG else None
    _home = os.path.realpath(os.path.expanduser("~"))
    _allow = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, *site.getsitepackages(),
                                             site.getusersitepackages(), "/dev", "/tmp", "/private/tmp", "/var/folders",
                                             "/private/var/folders", "/System/Library", "/Library/Fonts", "/usr", "/etc",
                                             "/private/etc", "/opt/homebrew", "/var/db/timezone", "/private/var/db/timezone",
                                             os.path.join(_home, "Library/Fonts"))}
    if os.environ.get("MPLCONFIGDIR"):
        _allow.add(os.path.realpath(os.environ["MPLCONFIGDIR"]))
    _allow.discard(_ROOT)

    def _log(line: str):
        if _fd is not None:
            os.write(_fd, (line + "\n").encode())

    def _inside(p: str, base: str) -> bool:
        return p == base or p.startswith(base.rstrip("/") + "/")

    def _check(raw, writing: bool, what: str):
        if isinstance(raw, int) or raw is None:           # file descriptors
            return
        try:
            p = os.path.realpath(os.path.abspath(os.fsdecode(raw)))
        except Exception:
            return
        if _inside(p, _ROOT):
            rel = os.path.relpath(p, _ROOT)
            if any(rel == d.rstrip("/") or rel.startswith(d) for d in _DENY) and not any(fnmatch.fnmatch(rel, g) for g in _EXCEPT):
                _log("BLOCKED " + rel)                      # inside the repository but not in the release (model tables, snapshots)
                raise PermissionError(f"replication guard: {rel} is not part of the release")
            _log(("W " if writing else "R ") + rel + ("/" if what != "open" else ""))
            return
        if _AUDIT and not any(_inside(p, a) for a in _allow):   # audit mode (building the release): log reads outside, refuse writes
            if writing:
                _log("BLOCKED W " + p); raise PermissionError(f"replication guard (audit): write outside the copy refused ({p})")
            _log("OUTSIDE " + p + ("/" if what != "open" else "")); return
        if "/cache/snapshots/" in p:
            _log("BLOCKED " + p); raise PermissionError(f"replication guard: the data hub is not part of the release ({p})")
        if any(_inside(p, a) for a in _allow) or ("font" in p.lower() and not writing):   # matplotlib scans the font folders
            return
        _log("BLOCKED " + p)
        raise PermissionError(f"replication guard: {what} outside the release refused ({p})")

    def _hook(event: str, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)))
            _check(path, writing, "open")
        elif event in ("os.listdir", "os.scandir"):
            _check(args[0] if args else ".", False, "listing")
        elif event == "sqlite3.connect":
            if _AUDIT:
                _log(f"OUTSIDE sqlite3.connect {args[0] if args else ''}"); return
            _log(f"BLOCKED sqlite3.connect {args[0] if args else ''}")
            raise PermissionError("replication guard: no step of the paper's run may open a database")

    sys.addaudithook(_hook)
