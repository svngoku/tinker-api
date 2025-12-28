import os
from dotenv import load_dotenv

load_dotenv()

import queue
import signal
import sys
import threading
import time

from app.worker.db import connect, init_db
from app.worker.tinker_runner import run_training_job


DB_PATH = os.getenv("DB_PATH", "/tmp/tinker_jobs.db")

conn = connect(DB_PATH)
init_db(conn)

JOB_QUEUE: "queue.Queue[str]" = queue.Queue()
SHUTDOWN = threading.Event()


def worker_loop():
    while not SHUTDOWN.is_set():
        try:
            job_id = JOB_QUEUE.get(timeout=1.0)
            if job_id is None:
                return
            run_training_job(conn, job_id)
        except queue.Empty:
            continue


def poll_pending_jobs():
    """Poll database for pending jobs and add them to queue."""
    while not SHUTDOWN.is_set():
        try:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status='queued' ORDER BY created_at ASC"
            ).fetchall()
            for row in rows:
                JOB_QUEUE.put(row["id"])
                conn.execute("UPDATE jobs SET status='pending' WHERE id=?", (row["id"],))
            conn.commit()
        except Exception as e:
            print(f"Error polling jobs: {e}")
        time.sleep(5)


def signal_handler(sig, frame):
    print("\nShutting down worker...")
    SHUTDOWN.set()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("Starting worker...")
    worker_thread = threading.Thread(target=worker_loop, daemon=True)
    worker_thread.start()

    poll_thread = threading.Thread(target=poll_pending_jobs, daemon=True)
    poll_thread.start()

    while not SHUTDOWN.is_set():
        time.sleep(1)
