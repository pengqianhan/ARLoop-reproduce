#!/usr/bin/env python3
"""Lightweight Google Cloud Storage directory sync helper (upload & download).

Supports both:
  1. `colab_cli.auth.get_credentials()` (when invoked from local WSL controller)
  2. `gcloud storage rsync` or `google.auth.default()` (when invoked inside a Colab VM)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


DEFAULT_BUCKET = "arloop-pengqianhan"


def _get_authorized_session():
    try:
        from colab_cli import auth  # type: ignore

        return auth.get_credentials()
    except Exception:
        import google.auth  # type: ignore
        from google.auth.transport.requests import AuthorizedSession  # type: ignore

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        return AuthorizedSession(creds)


def upload_dir(local_dir: Path, bucket: str, prefix: str, workers: int = 8) -> None:
    local_dir = local_dir.resolve()
    if not local_dir.exists():
        raise FileNotFoundError(f"Local directory does not exist: {local_dir}")

    # Fast path inside Colab VM when gcloud is available and authenticated
    if shutil.which("gcloud"):
        gs_uri = f"gs://{bucket}/{prefix.strip('/')}" if prefix.strip("/") else f"gs://{bucket}"
        res = subprocess.run(["gcloud", "storage", "rsync", "-r", str(local_dir), gs_uri], check=False)
        if res.returncode == 0:
            print(f"Synced {local_dir} -> {gs_uri} via gcloud storage rsync")
            return

    sess = _get_authorized_session()
    files = [p for p in local_dir.rglob("*") if p.is_file()]
    clean_prefix = prefix.strip("/")

    def _upload_one(file_path: Path) -> str:
        rel = file_path.relative_to(local_dir).as_posix()
        obj_name = f"{clean_prefix}/{rel}" if clean_prefix else rel
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"
            f"?uploadType=media&name={urllib.parse.quote(obj_name, safe='')}"
        )
        with file_path.open("rb") as fh:
            resp = sess.post(url, data=fh, headers={"Content-Type": "application/octet-stream"}, timeout=600)
        resp.raise_for_status()
        return obj_name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_upload_one, f) for f in files]
        for fut in as_completed(futs):
            print(f"Uploaded -> gs://{bucket}/{fut.result()}")


def download_prefix(bucket: str, prefix: str, local_dir: Path, workers: int = 8) -> None:
    local_dir = local_dir.resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    clean_prefix = prefix.strip("/")

    if shutil.which("gcloud"):
        gs_uri = f"gs://{bucket}/{clean_prefix}" if clean_prefix else f"gs://{bucket}"
        res = subprocess.run(["gcloud", "storage", "rsync", "-r", gs_uri, str(local_dir)], check=False)
        if res.returncode == 0:
            print(f"Synced {gs_uri} -> {local_dir} via gcloud storage rsync")
            return

    sess = _get_authorized_session()
    items = []
    page_token = None
    while True:
        params = {"prefix": f"{clean_prefix}/" if clean_prefix else ""}
        if page_token:
            params["pageToken"] = page_token
        resp = sess.get(f"https://storage.googleapis.com/storage/v1/b/{bucket}/o", params=params, timeout=120)
        resp.raise_for_status()
        body = resp.json()
        items.extend(body.get("items", []))
        page_token = body.get("nextPageToken")
        if not page_token:
            break

    def _download_one(item: dict) -> Path:
        name = item["name"]
        if name.endswith("/"):
            return local_dir
        rel = name[len(clean_prefix) + 1 :] if clean_prefix and name.startswith(clean_prefix + "/") else name
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}?alt=media"
        with sess.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        return dest

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_download_one, it) for it in items]
        for fut in as_completed(futs):
            print(f"Downloaded -> {fut.result()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync directories with GCS bucket.")
    parser.add_argument("action", choices=["upload", "download"])
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--prefix", required=True, help="Object key prefix inside the bucket")
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.action == "upload":
        upload_dir(args.local_dir, args.bucket, args.prefix, args.workers)
    else:
        download_prefix(args.bucket, args.prefix, args.local_dir, args.workers)


if __name__ == "__main__":
    main()
