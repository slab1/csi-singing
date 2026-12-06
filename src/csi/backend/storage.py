"""Storage abstraction for local filesystem and optional S3-compatible object storage."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol


class StorageBackend(Protocol):
    def put_file(self, local_path: Path, key: str) -> str:
        ...


class LocalStorage:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def put_file(self, local_path: Path, key: str) -> str:
        dest = self.root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        if local_path.resolve() != dest.resolve():
            dest.write_bytes(local_path.read_bytes())
        return str(dest)


class S3Storage:
    def __init__(self, bucket: str, prefix: str = "csi", endpoint_url: str | None = None):
        import boto3
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = boto3.client("s3", endpoint_url=endpoint_url)

    def put_file(self, local_path: Path, key: str) -> str:
        obj_key = f"{self.prefix}/{key.lstrip('/')}" if self.prefix else key.lstrip("/")
        self.client.upload_file(str(local_path), self.bucket, obj_key)
        return f"s3://{self.bucket}/{obj_key}"


def get_storage(local_root: Path) -> StorageBackend:
    bucket = os.environ.get("CSI_S3_BUCKET")
    if bucket:
        return S3Storage(
            bucket=bucket,
            prefix=os.environ.get("CSI_S3_PREFIX", "csi"),
            endpoint_url=os.environ.get("CSI_S3_ENDPOINT_URL"),
        )
    return LocalStorage(local_root)
