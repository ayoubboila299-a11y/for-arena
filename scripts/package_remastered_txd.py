#!/usr/bin/env python3
"""Package the user's original remastered TXDs without changing their bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile

REPOSITORY = "ayoubboila299-a11y/for-arena"
REVISION = "c0d8ad078e026d8140f56b0825934c87386d7de2"
PREFIX = "remasted skins for FP Bot/"
EXPECTED_COUNT = 298
API = "https://api.github.com/repos/" + REPOSITORY


def request(path, raw=False):
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GH_TOKEN or GITHUB_TOKEN is required")
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
        "User-Agent": "remastered-txd-collector",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    for attempt in range(5):
        try:
            with urlopen(Request(API + path, headers=headers), timeout=120) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(2 ** attempt)


def download(entry):
    data = request("/git/blobs/" + entry["sha"], raw=True)
    if len(data) != entry["size"]:
        raise ValueError("Size mismatch: " + entry["path"])
    git_blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if git_blob != entry["sha"]:
        raise ValueError("Git blob hash mismatch: " + entry["path"])
    if len(data) < 12:
        raise ValueError("Short RenderWare file: " + entry["path"])
    chunk_type, chunk_size, _version = struct.unpack_from("<III", data)
    if chunk_type != 0x16 or chunk_size > len(data) - 12:
        raise ValueError("Invalid RenderWare texture dictionary: " + entry["path"])
    return entry, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="Remastered_TXD_Originals.zip")
    parser.add_argument("--limit", type=int, default=None, help="For local smoke tests only")
    args = parser.parse_args()
    tree = json.loads(request("/git/trees/" + REVISION + "?recursive=1"))
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a truncated source tree")
    entries = sorted((entry for entry in tree["tree"]
                      if entry["type"] == "blob" and entry["path"].startswith(PREFIX)
                      and entry["path"].lower().endswith(".txd")), key=lambda e: e["path"].lower())
    if len(entries) != EXPECTED_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_COUNT} TXDs; found {len(entries)}")
    names = [entry["path"][len(PREFIX):] for entry in entries]
    if any('/' in name or not name for name in names) or len({n.lower() for n in names}) != len(names):
        raise RuntimeError("Unexpected subdirectory or duplicate TXD filename")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        entries = entries[:args.limit]
    manifest = ["filename\tbytes\tgit_blob_sha1"]
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        archive.write("Remastered_TXD_Collection/README.txt", "README.txt")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for entry, data in pool.map(download, entries):
                name = entry["path"][len(PREFIX):]
                archive.writestr("TXD/" + name, data)
                manifest.append(f"{name}\t{len(data)}\t{entry['sha']}")
                if len(manifest) % 25 == 1:
                    print(f"Packaged {len(manifest)-1}/{len(entries)}", flush=True)
        archive.writestr("MANIFEST.tsv", "\n".join(manifest) + "\n")
    with ZipFile(args.output) as archive:
        expected = len(entries) + 2
        if len(archive.infolist()) != expected or archive.testzip() is not None:
            raise RuntimeError("ZIP validation failed")
    print(f"Verified {len(entries)} unchanged TXDs: {Path(args.output).stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
