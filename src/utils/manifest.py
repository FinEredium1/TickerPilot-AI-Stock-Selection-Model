"""Run manifests: hash everything, every run (reviewer S10.9).

A manifest records SHA-256 digests of input files, output files, the config,
and the src/ tree, so any result can be tied to the exact code and data that
produced it -- and any silent file corruption (see the truncated common.py
incident, WORKLOG Phase 3.6) is detectable.

Usage:  from src.utils.manifest import write_manifest
        write_manifest("phase3", inputs=[...], outputs=[...])
Manifests land in data/manifests/<name>_<utc timestamp>.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

from src.utils.common import ROOT, abspath


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def src_tree_digest() -> str:
    """One digest over every .py file under src/ + the runners + config."""
    digest = hashlib.sha256()
    paths = []
    for base, _, files in os.walk(os.path.join(ROOT, "src")):
        for name in files:
            if name.endswith(".py"):
                paths.append(os.path.join(base, name))
    for extra in ("run_phase1.py", "run_phase2.py", "run_phase3.py",
                  os.path.join("configs", "default.yaml")):
        full = os.path.join(ROOT, extra)
        if os.path.exists(full):
            paths.append(full)
    for path in sorted(paths):
        rel = os.path.relpath(path, ROOT)
        digest.update(rel.encode())
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def write_manifest(
    name: str,
    inputs: list[str] | None = None,
    outputs: list[str] | None = None,
    extra: dict | None = None,
    out_dir: str | None = None,
) -> str:
    """Write a manifest JSON and return its path. Missing files are recorded
    as missing rather than silently skipped."""
    def entry(path: str) -> dict:
        full = abspath(path)
        if not os.path.exists(full):
            return {"path": path, "status": "MISSING"}
        return {
            "path": path,
            "sha256": sha256_file(full),
            "bytes": os.path.getsize(full),
            "mtime_utc": datetime.fromtimestamp(
                os.path.getmtime(full), tz=timezone.utc
            ).isoformat(),
        }

    manifest = {
        "name": name,
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "src_tree_sha256": src_tree_digest(),
        "inputs": [entry(p) for p in (inputs or [])],
        "outputs": [entry(p) for p in (outputs or [])],
        "extra": extra or {},
    }
    out_dir = out_dir or abspath(os.path.join("data", "manifests"))
    os.makedirs(out_dir, exist_ok=True)
    stamp = manifest["created_utc"].replace(":", "").replace("-", "")
    out_path = os.path.join(out_dir, f"{name}_{stamp}.json")
    tmp = out_path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return out_path
