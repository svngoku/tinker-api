import os
from dotenv import load_dotenv

load_dotenv()

import json
import uuid
import hashlib
import queue
import threading
from typing import Optional, Dict, Any

from robyn import Robyn, Response, jsonify

from app.api.db import connect, init_db
from app.api.routes import health, sessions, jobs, sampling, hf_import


DB_PATH = os.getenv("DB_PATH", "/tmp/tinker_jobs.db")
API_KEY = os.getenv("API_KEY", "")

conn = connect(DB_PATH)
init_db(conn)

JOB_QUEUE: "queue.Queue[str]" = queue.Queue()


def require_auth(request) -> Optional[Response]:
    if not API_KEY:
        return None
    auth = (request.headers.get("authorization") or "").strip()
    if auth != f"Bearer {API_KEY}":
        return Response(
            status_code=401,
            description=jsonify({"error": "unauthorized"}),
            headers={"Content-Type": "application/json"}
        )
    return None


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


app = Robyn(__file__)


health.register_routes(app, require_auth)
sessions.register_routes(app, require_auth, conn, sha256_bytes)
jobs.register_routes(app, require_auth, conn, JOB_QUEUE)
sampling.register_routes(app, require_auth)
hf_import.register_routes(app, require_auth, conn, sha256_bytes)


if __name__ == "__main__":
    app.start(port=int(os.getenv("PORT", "8080")))
