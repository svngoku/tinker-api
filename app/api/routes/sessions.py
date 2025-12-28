import json
import uuid
import os

from robyn import Response, jsonify

from app.worker.tinker_runner import list_supported_models


DATA_DIR = os.getenv("DATA_DIR", "/tmp/tinker_data")

os.makedirs(DATA_DIR, exist_ok=True)


def _error_response(message: str, status_code: int) -> Response:
    return Response(
        status_code=status_code,
        description=jsonify({"error": message}),
        headers={"Content-Type": "application/json"}
    )


def register_routes(app, require_auth, conn, sha256_bytes):
    @app.get("/v1/models")
    def list_models(request):
        err = require_auth(request)
        if err:
            return err
        try:
            return {"models": list_supported_models()}
        except Exception as e:
            return _error_response(f"Tinker service unavailable: {e}", 503)

    @app.post("/v1/datasets")
    async def upload_dataset(request):
        err = require_auth(request)
        if err:
            return err

        files = getattr(request, "files", None) or {}
        raw = None
        filename = None

        if files:
            filename = next(iter(files.keys()))
            raw = files[filename]
        else:
            body = request.body
            if isinstance(body, (bytes, bytearray)):
                raw = bytes(body)
                filename = "dataset.jsonl"
            elif isinstance(body, str) and body.strip():
                raw = body.encode("utf-8")
                filename = "dataset.jsonl"
            else:
                return _error_response("Send multipart file or raw bytes body", 400)

        ds_id = str(uuid.uuid4())
        digest = sha256_bytes(raw)
        path = os.path.join(DATA_DIR, f"{ds_id}.jsonl")
        with open(path, "wb") as f:
            f.write(raw)

        from app.api.db import now
        conn.execute(
            "INSERT INTO datasets (id, filename, path, sha256, created_at) VALUES (?, ?, ?, ?, ?)",
            (ds_id, filename, path, digest, now()),
        )
        conn.commit()
        return {"dataset_id": ds_id, "sha256": digest}
