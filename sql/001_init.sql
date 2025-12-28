PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY,
  filename TEXT NOT NULL,
  path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  base_model TEXT NOT NULL,
  rank INTEGER NOT NULL,
  learning_rate REAL NOT NULL,
  steps INTEGER NOT NULL,
  batch_size INTEGER NOT NULL,
  checkpoint_every INTEGER NOT NULL,
  dataset_id TEXT NOT NULL,
  status TEXT NOT NULL,
  step INTEGER NOT NULL,
  loss REAL,
  created_at REAL NOT NULL,
  started_at REAL,
  ended_at REAL,
  error TEXT,
  cancelled INTEGER NOT NULL,
  resume_checkpoint_path TEXT,
  final_checkpoint_path TEXT,
  sampler_path TEXT,
  FOREIGN KEY(dataset_id) REFERENCES datasets(id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
  job_id TEXT NOT NULL,
  name TEXT NOT NULL,
  path TEXT NOT NULL,
  created_at REAL NOT NULL,
  PRIMARY KEY (job_id, name),
  FOREIGN KEY(job_id) REFERENCES jobs(id)
);
