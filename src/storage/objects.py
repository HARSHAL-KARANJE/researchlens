# Object storage for original PDFs and generated reports.
#
#   LocalObjectStore: a folder (a laptop, the tests)
#   S3ObjectStore:    any S3-compatible service: MinIO in Docker, Amazon S3, Cloudflare R2, ...
#
# Keys are built by `document_key` / `report_key` and always start with the owner's id
# (users/<owner>/...), so a key can never point into another user's space. The API never
# hands a raw key to a client: downloads go through an endpoint that checks ownership first.

from __future__ import annotations

import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Protocol

import config.settings as cfg

KEY = re.compile(r"^users/[0-9a-f-]{36}/[A-Za-z0-9/_.-]+$")


def document_key(owner_id: uuid.UUID, document_id: uuid.UUID) -> str:
    return f"users/{owner_id}/documents/{document_id}/original.pdf"


def report_key(owner_id: uuid.UUID, report_id: str) -> str:
    return f"users/{owner_id}/reports/{report_id}.pdf"


def _check(key: str) -> str:
    if not KEY.match(key) or ".." in key:
        raise ValueError(f"invalid object key: {key!r}")
    return key


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> None: ...
    def get(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...
    def exists(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> int: ...
    def ping(self) -> bool: ...


class LocalObjectStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / _check(key)).resolve()
        if self.root not in path.parents:
            raise ValueError("object key escapes the storage folder")
        return path

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename: a crash never leaves half a file under the real name
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def get(self, key: str) -> bytes:
        path = self._path(key)
        if not path.exists():
            raise FileNotFoundError(key)
        return path.read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete_prefix(self, prefix: str) -> int:
        folder = (self.root / prefix).resolve()
        if self.root not in folder.parents or not folder.exists():
            return 0
        count = 0
        for path in sorted(folder.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
                count += 1
            else:
                path.rmdir()
        folder.rmdir()
        return count

    def ping(self) -> bool:
        return self.root.exists()


class S3ObjectStore:
    def __init__(
        self,
        bucket: str,
        endpoint_url: str | None = None,
        region: str = "us-east-1",
        access_key: str | None = None,
        secret_key: str | None = None,
        client=None,
    ):
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        # Amazon S3 itself (no custom endpoint): ask for encryption at rest on every put
        self.encrypt = not endpoint_url
        self.client = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            region_name=region,
            aws_access_key_id=access_key or None,
            aws_secret_access_key=secret_key or None,
            # Path-style addressing works with MinIO; retries smooth over brief outages
            config=Config(
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
                connect_timeout=5,
                read_timeout=60,
            ),
        )

    def ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        extra = {}
        if self.encrypt:
            # Decided by THIS store's endpoint, not the global setting: S3-compatible servers
            # (MinIO, RustFS) need their own KMS / master key for SSE, so it is not requested there
            extra["ServerSideEncryption"] = "AES256"
        self.client.put_object(Bucket=self.bucket, Key=_check(key), Body=data, ContentType=content_type, **extra)

    def get(self, key: str) -> bytes:
        from botocore.exceptions import ClientError

        try:
            return self.client.get_object(Bucket=self.bucket, Key=_check(key))["Body"].read()
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                raise FileNotFoundError(key) from e
            raise

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=_check(key))

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=_check(key))
            return True
        except ClientError:
            return False

    def delete_prefix(self, prefix: str) -> int:
        count = 0
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})
                count += len(keys)
        return count

    def presigned_url(self, key: str, seconds: int = 300) -> str:
        # Only after the caller checked ownership; short-lived
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": _check(key)}, ExpiresIn=seconds
        )

    def ping(self) -> bool:
        try:
            self.client.head_bucket(Bucket=self.bucket)
            return True
        except Exception:
            return False


def open_object_store() -> ObjectStore:
    if cfg.STORAGE_BACKEND == "s3":
        store = S3ObjectStore(cfg.S3_BUCKET, cfg.S3_ENDPOINT_URL, cfg.S3_REGION, cfg.S3_ACCESS_KEY, cfg.S3_SECRET_KEY)
        store.ensure_bucket()
        return store
    if cfg.STORAGE_BACKEND == "local":
        return LocalObjectStore(cfg.STORAGE_DIR)
    raise ValueError(f"unknown STORAGE_BACKEND {cfg.STORAGE_BACKEND!r} (local or s3)")
