"""Download only processed data, pin the revision, resume and verify every file."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from urllib.parse import quote

import requests

from .common import DATASET_REPO, ROOT, atomic_json, now, sha256_file

ENDPOINT = "https://huggingface.co"
PRINT_LOCK = threading.Lock()


def log(message):
    with PRINT_LOCK:
        print(f"{now()} {message}", flush=True)


def session():
    result = requests.Session()
    result.headers["User-Agent"] = "MUSE-reproduction/1.0"
    result.headers["Accept-Encoding"] = "identity"
    return result


def request_retry(client, url, **kwargs):
    for attempt in range(20):
        try:
            response = client.get(url, timeout=(15, 90), **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                delay = min(60, max(int(response.headers.get("Retry-After", 0)), 2 ** min(attempt, 5)))
                response.close()
                log(f"HTTP retry {attempt + 1}, wait={delay}s")
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            if attempt == 19:
                raise
            log(f"Network retry {attempt + 1}: {type(exc).__name__}")
            time.sleep(min(30, attempt + 2))
    raise RuntimeError("HTTP retry limit exceeded")


def selected_files(manifest, bootstrap):
    if manifest["repo"] != DATASET_REPO:
        raise ValueError("Unexpected dataset repository")
    files = manifest["files"]
    if bootstrap:
        files = [x for x in files if x["path"].startswith("feature_map/") or x["path"].endswith("-000000.parquet")]
    return files


def checksum_matches(path, entry):
    if path.stat().st_size != entry["size"]:
        return False
    if entry["sha256"]:
        return sha256_file(path) == entry["sha256"]
    digest = hashlib.sha1()
    digest.update(f"blob {entry['size']}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == entry["git_blob"]


def download_one(entry, manifest, destination, endpoint, verify_only=False):
    path = destination / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = path.with_name(path.name + ".verified.json")
    if path.exists():
        if checksum_matches(path, entry):
            atomic_json(marker, {"revision": manifest["revision"], "sha256": entry["sha256"], "bytes": entry["size"], "verified_at": now()})
            return entry["path"]
        raise RuntimeError(f"Existing file fails checksum; preserved for inspection: {path}")
    if verify_only:
        raise FileNotFoundError(path)
    partial = path.with_name(path.name + ".partial")
    client = session()
    started = time.monotonic()
    for attempt in range(20):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == entry["size"]:
            break
        if offset > entry["size"]:
            raise ValueError(f"Oversized partial file, preserved: {partial}")
        url = f"{endpoint}/datasets/{DATASET_REPO}/resolve/{manifest['revision']}/{quote(entry['path'], safe='/')}"
        try:
            with request_retry(client, url, stream=True, headers={"Range": f"bytes={offset}-"} if offset else {}) as response:
                if offset and response.status_code != 206:
                    # A server ignoring Range must never be appended to existing bytes.
                    raise RuntimeError(f"Server ignored Range at offset {offset}: {entry['path']}")
                if offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError("Content-Range does not match saved offset")
                with partial.open("ab" if offset else "wb") as handle:
                    for block in response.iter_content(chunk_size=4 << 20):
                        handle.write(block)
                    handle.flush()
                    os.fsync(handle.fileno())
            if partial.stat().st_size == entry["size"]:
                break
        except requests.RequestException as exc:
            log(f"Resume {entry['path']} retry={attempt + 1}: {type(exc).__name__}")
            time.sleep(min(30, attempt + 2))
    if not checksum_matches(partial, entry):
        raise RuntimeError(f"Checksum failed; partial preserved: {partial}")
    os.replace(partial, path)
    atomic_json(marker, {"revision": manifest["revision"], "sha256": entry["sha256"], "bytes": entry["size"], "verified_at": now()})
    elapsed = time.monotonic() - started
    log(f"Verified {entry['path']} bytes={entry['size']} seconds={elapsed:.1f}")
    return entry["path"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--only", choices=("bootstrap", "all"), default="all")
    args = parser.parse_args()
    data = ROOT / "data" / "taobao-mm"
    data.mkdir(parents=True, exist_ok=True)
    with (data / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((ROOT / "configs/dataset.lock.json").read_text())
        entries = selected_files(manifest, args.only == "bootstrap")
        entries = sorted(entries, key=lambda x: (not x["path"].startswith("feature_map/"), not x["path"].endswith("000000.parquet"), x["path"].startswith("test/"), x["path"]))
        missing = sum(x["size"] for x in entries if not (data / x["path"]).exists())
        if not args.verify_only and shutil.disk_usage(data).free < missing:
            raise RuntimeError("Insufficient space for selected data files")
        atomic_json(data / "download_status.json", {"phase": "downloading", "revision": manifest["revision"], "started_at": now(), "required_files": len(entries)})
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download_one, e, manifest, data, args.endpoint, args.verify_only) for e in entries]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                atomic_json(data / "download_status.json", {"phase": "downloading", "revision": manifest["revision"], "verified_files": index, "required_files": len(entries), "updated_at": now()})
        atomic_json(data / "download_status.json", {"phase": "verified", "revision": manifest["revision"], "verified_files": len(entries), "required_files": len(entries), "scope": args.only, "completed_at": now()})


if __name__ == "__main__":
    main()
