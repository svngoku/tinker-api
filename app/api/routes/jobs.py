import json
import time
import uuid

from robyn import Response, jsonify

from app.api.db import now, row_to_dict


def _error_response(message: str, status_code: int) -> Response:
    return Response(
        status_code=status_code,
        description=jsonify({"error": message}),
        headers={"Content-Type": "application/json"}
    )


def register_routes(app, require_auth, conn, JOB_QUEUE):
    @app.post("/v1/jobs")
    async def create_job(request):
        err = require_auth(request)
        if err:
            return err

        body = request.body if isinstance(request.body, dict) else json.loads(request.body)

        job_id = str(uuid.uuid4())
        base_model = body["base_model"]
        dataset_id = body["dataset_id"]
        rank = int(body.get("rank", 32))
        learning_rate = float(body.get("learning_rate", 1e-4))
        steps = int(body.get("steps", 100))
        batch_size = int(body.get("batch_size", 0))
        checkpoint_every = int(body.get("checkpoint_every", 0))
        resume_checkpoint_path = body.get("resume_checkpoint_path")

        ds = conn.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        if not ds:
            return _error_response("dataset_id not found", 404)

        conn.execute(
            """INSERT INTO jobs
               (id, base_model, rank, learning_rate, steps, batch_size, checkpoint_every, dataset_id,
                status, step, loss, created_at, started_at, ended_at, error, cancelled,
                resume_checkpoint_path, final_checkpoint_path, sampler_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, 0, ?, NULL, NULL)""",
            (job_id, base_model, rank, learning_rate, steps, batch_size, checkpoint_every,
             dataset_id, "queued", 0, None, now(), resume_checkpoint_path),
        )
        conn.commit()

        JOB_QUEUE.put(job_id)
        return {"job_id": job_id}

    @app.get("/v1/jobs/:id")
    async def get_job(request):
        err = require_auth(request)
        if err:
            return err

        job_id = request.path_params["id"]
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not job:
            return _error_response("not found", 404)

        checkpoints = conn.execute(
            "SELECT name, path, created_at FROM checkpoints WHERE job_id=? ORDER BY created_at ASC",
            (job_id,)
        ).fetchall()

        return {"job": row_to_dict(job), "checkpoints": [row_to_dict(r) for r in checkpoints]}

    @app.post("/v1/jobs/:id/cancel")
    async def cancel_job(request):
        err = require_auth(request)
        if err:
            return err

        job_id = request.path_params["id"]
        conn.execute("UPDATE jobs SET cancelled=1 WHERE id=?", (job_id,))
        conn.commit()
        return {"ok": True, "job_id": job_id}
