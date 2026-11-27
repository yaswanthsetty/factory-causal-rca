"""
Dataset integrity utilities for the causRCA raw copy.

Purpose (Stage 3/4):
  * Build a per-file SHA-256 manifest of the extracted raw dataset so that the exact
    bytes used by every later stage are verifiable.
  * Verify an existing manifest against the files on disk.

This module is READ-ONLY with respect to data/raw: it never writes into it.

Usage:
    python -m src.exploration.dataset_manifest build   --raw data/raw --out data/metadata/dataset_manifest.json
    python -m src.exploration.dataset_manifest verify  --raw data/raw --manifest data/metadata/dataset_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = REPO_ROOT / "data" / "raw"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "metadata" / "dataset_manifest.json"
ZIP_PATH = REPO_ROOT / "dataset_causRCA.zip"

CHUNK = 1 << 20  # 1 MiB


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def build(raw: Path, out: Path) -> dict:
    files = iter_files(raw)
    entries = [
        {
            "path": p.relative_to(raw).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in files
    ]
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": f"src/exploration/dataset_manifest.py (python {platform.python_version()})",
        "raw_root": raw.relative_to(REPO_ROOT).as_posix(),
        # The archive this copy came from. Hash recorded so the exact input is pinned.
        "source_archive": {
            "path": ZIP_PATH.name,
            "bytes": ZIP_PATH.stat().st_size,
            "sha256": sha256_file(ZIP_PATH),
        },
        "file_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify(raw: Path, manifest_path: Path) -> tuple[bool, list[str]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []

    expected = {e["path"]: e for e in manifest["files"]}
    found = {p.relative_to(raw).as_posix(): p for p in iter_files(raw)}

    for rel, entry in sorted(expected.items()):
        if rel not in found:
            problems.append(f"MISSING  {rel}")
            continue
        actual_bytes = found[rel].stat().st_size
        if actual_bytes != entry["bytes"]:
            problems.append(f"SIZE     {rel}: expected {entry['bytes']} got {actual_bytes}")
        actual_hash = sha256_file(found[rel])
        if actual_hash != entry["sha256"]:
            problems.append(f"HASH     {rel}: expected {entry['sha256'][:12]}… got {actual_hash[:12]}…")

    for rel in sorted(set(found) - set(expected)):
        problems.append(f"EXTRA    {rel}")

    zip_expected = manifest["source_archive"]["sha256"]
    zip_actual = sha256_file(ZIP_PATH)
    if zip_actual != zip_expected:
        problems.append(f"ZIP HASH {ZIP_PATH.name}: expected {zip_expected[:12]}… got {zip_actual[:12]}…")

    return (not problems), problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build", "verify"])
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.command == "build":
        out = args.out or args.manifest
        m = build(args.raw, out)
        print(f"manifest written : {out}")
        print(f"files hashed     : {m['file_count']}")
        print(f"total bytes      : {m['total_bytes']}")
        print(f"source archive   : {m['source_archive']['path']} sha256={m['source_archive']['sha256']}")
        return 0

    ok, problems = verify(args.raw, args.manifest)
    if ok:
        n = json.loads(args.manifest.read_text(encoding="utf-8"))["file_count"]
        print(f"VERIFY OK: {n} files match manifest; source archive hash matches.")
        return 0
    print(f"VERIFY FAILED: {len(problems)} problem(s)")
    for p in problems[:50]:
        print("  ", p)
    if len(problems) > 50:
        print(f"   … and {len(problems) - 50} more")
    return 1


if __name__ == "__main__":
    sys.exit(main())
