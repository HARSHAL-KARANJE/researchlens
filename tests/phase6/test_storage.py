# Object storage: the local folder backend, and the S3 backend against botocore's Stubber
# (exact S3 API calls, no network). tests/phase6/test_integration.py runs it against MinIO.

import uuid

import pytest

from src.storage.objects import LocalObjectStore, S3ObjectStore, document_key, report_key

OWNER = uuid.UUID("11111111-1111-1111-1111-111111111111")
DOC = uuid.UUID("22222222-2222-2222-2222-222222222222")


def test_keys_are_under_the_owner():
    assert document_key(OWNER, DOC) == f"users/{OWNER}/documents/{DOC}/original.pdf"
    assert report_key(OWNER, "abc").startswith(f"users/{OWNER}/reports/")


def test_local_store_round_trip_and_prefix_delete(tmp_path):
    store = LocalObjectStore(tmp_path)
    key = document_key(OWNER, DOC)
    store.put(key, b"%PDF-1")
    assert store.exists(key) and store.get(key) == b"%PDF-1"
    store.put(report_key(OWNER, "r1"), b"r")
    assert store.delete_prefix(f"users/{OWNER}") == 2
    assert not store.exists(key)
    with pytest.raises(FileNotFoundError):
        store.get(key)
    assert not list(tmp_path.rglob(".tmp-*"))  # atomic writes leave no temp files


def test_s3_store_makes_the_expected_calls():
    import boto3
    from botocore.stub import Stubber

    client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    store = S3ObjectStore("bucket", client=client)
    key = document_key(OWNER, DOC)
    with Stubber(client) as stub:
        stub.add_response(
            "put_object",
            {},
            {
                "Bucket": "bucket",
                "Key": key,
                "Body": b"%PDF",
                "ContentType": "application/pdf",
                "ServerSideEncryption": "AES256",
            },
        )
        stub.add_response("get_object", {"Body": __import__("io").BytesIO(b"%PDF")}, {"Bucket": "bucket", "Key": key})
        stub.add_client_error("get_object", "NoSuchKey", http_status_code=404)
        stub.add_response("delete_object", {}, {"Bucket": "bucket", "Key": key})
        store.put(key, b"%PDF")
        assert store.get(key) == b"%PDF"
        with pytest.raises(FileNotFoundError):
            store.get(key)
        store.delete(key)
        stub.assert_no_pending_responses()


def test_s3_compatible_endpoint_gets_no_sse_request():
    # Found by the first CI run against a real S3-compatible server: requesting SSE-S3 there
    # fails without a server-side master key. The decision follows THIS store's endpoint.
    import boto3
    from botocore.stub import Stubber

    client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    store = S3ObjectStore("bucket", endpoint_url="http://s3:9000", client=client)
    key = document_key(OWNER, DOC)
    with Stubber(client) as stub:
        stub.add_response(
            "put_object", {}, {"Bucket": "bucket", "Key": key, "Body": b"%PDF", "ContentType": "application/pdf"}
        )
        store.put(key, b"%PDF")
        stub.assert_no_pending_responses()


def test_s3_presigned_urls_are_short_lived():
    import boto3

    client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    url = S3ObjectStore("bucket", client=client).presigned_url(document_key(OWNER, DOC), seconds=120)
    assert "Expires=" in url or "X-Amz-Expires=120" in url
