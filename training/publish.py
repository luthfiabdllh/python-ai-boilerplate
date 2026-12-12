"""Shared by every training script: put an ONNX file in place and record it
in the manifest the inference module reads.

    publish(onnx_bytes, name="tabular-classifier", version="1.0.0", metadata={...})

writes `<out>/<name>/<version>/model.onnx`, computes its SHA-256 and updates
`<out>/manifest.json` (other models are kept). With `upload=True` the file and
the manifest are copied to the INFERENCE_S3_* bucket — upload the model
first, the manifest last, so the service never sees a manifest pointing to a
missing file.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path(".models")


def publish(
    model: bytes,
    *,
    name: str,
    version: str,
    metadata: dict[str, Any],
    out: Path = DEFAULT_OUT,
    upload: bool = False,
) -> Path:
    relative = f"{name}/{version}/model.onnx"
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model)

    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": []}
    entry = {
        "name": name,
        "version": version,
        "file": relative,
        "sha256": hashlib.sha256(model).hexdigest(),
        "metadata": metadata,
    }
    manifest["models"] = [m for m in manifest["models"] if m["name"] != name] + [entry]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {path} ({len(model) / 1024:.0f} KiB), manifest {manifest_path}")

    if upload:
        _upload(path, relative, manifest_path)
    return path


def _upload(path: Path, key: str, manifest_path: Path) -> None:
    import boto3

    from app.modules.inference.settings import InferenceSettings

    s = InferenceSettings()
    secret = s.s3_secret_access_key
    client = boto3.client(
        "s3",
        endpoint_url=s.s3_endpoint_url,
        region_name=s.s3_region,
        aws_access_key_id=s.s3_access_key_id,
        aws_secret_access_key=secret.get_secret_value() if secret else None,
    )
    if s.s3_bucket not in {b["Name"] for b in client.list_buckets().get("Buckets", [])}:
        client.create_bucket(Bucket=s.s3_bucket)
    prefix = f"{s.s3_prefix.strip('/')}/" if s.s3_prefix.strip("/") else ""
    client.upload_file(str(path), s.s3_bucket, prefix + key)
    client.upload_file(str(manifest_path), s.s3_bucket, prefix + s.manifest)
    print(f"uploaded to s3://{s.s3_bucket}/{prefix}{key} and the manifest")
