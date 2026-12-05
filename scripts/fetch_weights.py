#!/usr/bin/env python3
"""Download the released model checkpoints into checkpoints/ and verify them.

The 1024-d backbone checkpoints are too large for a comfortable git clone, so
they are published as assets on the ``weights-v2`` GitHub release. This script
fetches them, checks each file against ``checkpoints/SHA256SUMS`` and exits
non-zero on any mismatch.

Usage:
    python scripts/fetch_weights.py             # download what is missing
    python scripts/fetch_weights.py --force     # re-download everything
    python scripts/fetch_weights.py --check-only  # verify local files only

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request

RELEASE_TAG = "weights-v2"
RELEASE_BASE = (
    "https://github.com/v1b0dh/animalnoseprints/releases/download/" + RELEASE_TAG
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS_DIR = os.path.join(REPO_ROOT, "checkpoints")
MANIFEST_PATH = os.path.join(CHECKPOINTS_DIR, "SHA256SUMS")

# Files that are distributed through the release rather than tracked in git.
RELEASED_FILES = ("teacher_best.pth", "dnnet_v3_best.pth", "best.onnx")

CHUNK = 1024 * 1024


def parse_manifest(path: str = MANIFEST_PATH):
    """Return {filename: sha256} from the checksum manifest."""
    entries = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"malformed manifest line: {line!r}")
            digest, name = parts
            entries[os.path.basename(name)] = digest.lower()
    return entries


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: str) -> None:
    """Stream ``url`` to ``dest`` atomically (via a .part file)."""
    tmp = dest + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "dogid-fetch-weights"})
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100.0 * done / total
                sys.stdout.write(
                    f"\r    {os.path.basename(dest)}: {done / 1e6:6.1f}/{total / 1e6:.1f} MB ({pct:5.1f}%)"
                )
            else:
                sys.stdout.write(f"\r    {os.path.basename(dest)}: {done / 1e6:6.1f} MB")
            sys.stdout.flush()
    sys.stdout.write("\n")
    shutil.move(tmp, dest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download files even when their hash matches")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify the local files without downloading anything",
    )
    parser.add_argument("--manifest", default=MANIFEST_PATH, help="path to SHA256SUMS")
    args = parser.parse_args(argv)

    manifest = parse_manifest(args.manifest)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    failures = []
    for name in RELEASED_FILES:
        expected = manifest.get(name)
        if not expected:
            print(f"[FAIL] {name} is not listed in {args.manifest}")
            failures.append(name)
            continue

        dest = os.path.join(CHECKPOINTS_DIR, name)
        if os.path.exists(dest) and not args.force:
            actual = sha256_file(dest)
            if actual == expected:
                print(f"[OK]   {name} already present and verified")
                continue
            print(f"[WARN] {name} hash mismatch locally; re-downloading")

        if args.check_only:
            print(f"[FAIL] {name} is missing or corrupt")
            failures.append(name)
            continue

        url = f"{RELEASE_BASE}/{name}"
        print(f"[GET]  {url}")
        try:
            download(url, dest)
        except urllib.error.HTTPError as exc:
            print(f"[FAIL] {name}: HTTP {exc.code} from {url}")
            failures.append(name)
            continue
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"[FAIL] {name}: {exc}")
            failures.append(name)
            continue

        actual = sha256_file(dest)
        if actual != expected:
            print(f"[FAIL] {name}: checksum mismatch (expected {expected}, got {actual})")
            os.remove(dest)
            failures.append(name)
        else:
            print(f"[OK]   {name} downloaded and verified")

    if failures:
        print(f"\n{len(failures)} file(s) failed: {', '.join(failures)}")
        print("Check network access or download them manually from:")
        print(f"  https://github.com/v1b0dh/animalnoseprints/releases/tag/{RELEASE_TAG}")
        return 1

    print("\nAll weights present and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
