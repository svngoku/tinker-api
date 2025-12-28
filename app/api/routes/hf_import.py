"""
HuggingFace Dataset Import Routes

Endpoints for importing datasets from HuggingFace Hub.
"""

import json
import uuid
import os

from robyn import Response, jsonify

from app.api.hf_datasets import (
    load_hf_dataset,
    save_as_jsonl,
    estimate_training_params,
    get_popular_qa_datasets,
    DatasetInfo
)


DATA_DIR = os.getenv("DATA_DIR", "/tmp/tinker_data")
os.makedirs(DATA_DIR, exist_ok=True)


def _error_response(message: str, status_code: int) -> Response:
    return Response(
        status_code=status_code,
        description=jsonify({"error": message}),
        headers={"Content-Type": "application/json"}
    )


def _success_response(data: dict, status_code: int = 200) -> Response:
    return Response(
        status_code=status_code,
        description=jsonify(data),
        headers={"Content-Type": "application/json"}
    )


def register_routes(app, require_auth, conn, sha256_bytes):
    
    @app.get("/v1/hf/datasets/popular")
    def list_popular_datasets(request):
        """List popular Q&A datasets from HuggingFace."""
        err = require_auth(request)
        if err:
            return err
        return {"datasets": get_popular_qa_datasets()}
    
    @app.post("/v1/hf/datasets/preview")
    async def preview_hf_dataset(request):
        """
        Preview a HuggingFace dataset before importing.
        Returns column info, sample examples, and recommended training params.
        """
        err = require_auth(request)
        if err:
            return err
        
        try:
            body = request.body if isinstance(request.body, dict) else json.loads(request.body)
        except json.JSONDecodeError:
            return _error_response("Invalid JSON body", 400)
        
        dataset_name = body.get("dataset_name")
        if not dataset_name:
            return _error_response("dataset_name is required", 400)
        
        subset = body.get("subset")
        split = body.get("split")
        input_column = body.get("input_column")
        output_column = body.get("output_column")
        
        try:
            # Load small preview (max 10 examples)
            examples, info = load_hf_dataset(
                dataset_name=dataset_name,
                subset=subset,
                split=split,
                max_examples=10,
                input_column=input_column,
                output_column=output_column,
                streaming=True  # Use streaming for preview to avoid downloading full dataset
            )
            
            return {
                "dataset_name": info.name,
                "columns": info.columns,
                "detected_input_column": info.input_column,
                "detected_output_column": info.output_column,
                "has_context": info.has_context,
                "context_column": info.context_column,
                "split_used": info.split_used,
                "preview_count": len(examples),
                "sample_examples": info.sample_examples[:3]
            }
            
        except ValueError as e:
            return _error_response(str(e), 400)
        except Exception as e:
            return _error_response(f"Failed to preview dataset: {e}", 500)
    
    @app.post("/v1/hf/datasets/import")
    async def import_hf_dataset(request):
        """
        Import a HuggingFace dataset and convert to JSONL format.
        Returns dataset_id and recommended training parameters.
        """
        err = require_auth(request)
        if err:
            return err
        
        try:
            body = request.body if isinstance(request.body, dict) else json.loads(request.body)
        except json.JSONDecodeError:
            return _error_response("Invalid JSON body", 400)
        
        dataset_name = body.get("dataset_name")
        if not dataset_name:
            return _error_response("dataset_name is required", 400)
        
        subset = body.get("subset")
        split = body.get("split")
        max_examples = body.get("max_examples")
        input_column = body.get("input_column")
        output_column = body.get("output_column")
        
        # Validate max_examples
        if max_examples is not None:
            try:
                max_examples = int(max_examples)
                if max_examples <= 0:
                    return _error_response("max_examples must be positive", 400)
            except (TypeError, ValueError):
                return _error_response("max_examples must be an integer", 400)
        
        try:
            # Load full dataset
            examples, info = load_hf_dataset(
                dataset_name=dataset_name,
                subset=subset,
                split=split,
                max_examples=max_examples,
                input_column=input_column,
                output_column=output_column,
                streaming=False
            )
            
            if not examples:
                return _error_response("No valid examples found in dataset", 400)
            
            # Generate dataset ID and save
            ds_id = str(uuid.uuid4())
            jsonl_path = os.path.join(DATA_DIR, f"{ds_id}.jsonl")
            save_as_jsonl(examples, jsonl_path)
            
            # Compute hash
            with open(jsonl_path, "rb") as f:
                digest = sha256_bytes(f.read())
            
            # Save to database
            from app.api.db import now
            conn.execute(
                "INSERT INTO datasets (id, filename, path, sha256, created_at) VALUES (?, ?, ?, ?, ?)",
                (ds_id, f"hf:{dataset_name}", jsonl_path, digest, now()),
            )
            conn.commit()
            
            # Get training recommendations
            recommendations = estimate_training_params(len(examples))
            
            return {
                "dataset_id": ds_id,
                "sha256": digest,
                "source": f"huggingface:{dataset_name}",
                "subset": subset,
                "split_used": info.split_used,
                "num_examples": info.num_examples,
                "input_column": info.input_column,
                "output_column": info.output_column,
                "has_context": info.has_context,
                "sample_examples": info.sample_examples[:2],
                "training_recommendations": recommendations
            }
            
        except ValueError as e:
            return _error_response(str(e), 400)
        except Exception as e:
            return _error_response(f"Failed to import dataset: {e}", 500)
    
    @app.post("/v1/hf/datasets/import-and-train")
    async def import_and_create_job(request):
        """
        Import a HuggingFace dataset and immediately create a training job.
        Convenience endpoint that combines import + job creation.
        """
        err = require_auth(request)
        if err:
            return err
        
        try:
            body = request.body if isinstance(request.body, dict) else json.loads(request.body)
        except json.JSONDecodeError:
            return _error_response("Invalid JSON body", 400)
        
        # Required fields
        dataset_name = body.get("dataset_name")
        base_model = body.get("base_model")
        
        if not dataset_name:
            return _error_response("dataset_name is required", 400)
        if not base_model:
            return _error_response("base_model is required", 400)
        
        # Dataset options
        subset = body.get("subset")
        split = body.get("split")
        max_examples = body.get("max_examples")
        input_column = body.get("input_column")
        output_column = body.get("output_column")
        
        # Training options (optional - will use recommendations if not provided)
        rank = body.get("rank", 16)
        learning_rate = body.get("learning_rate")
        steps = body.get("steps")
        batch_size = body.get("batch_size")
        checkpoint_every = body.get("checkpoint_every")
        
        try:
            # Load dataset
            examples, info = load_hf_dataset(
                dataset_name=dataset_name,
                subset=subset,
                split=split,
                max_examples=max_examples,
                input_column=input_column,
                output_column=output_column,
                streaming=False
            )
            
            if not examples:
                return _error_response("No valid examples found in dataset", 400)
            
            # Save dataset
            ds_id = str(uuid.uuid4())
            jsonl_path = os.path.join(DATA_DIR, f"{ds_id}.jsonl")
            save_as_jsonl(examples, jsonl_path)
            
            with open(jsonl_path, "rb") as f:
                digest = sha256_bytes(f.read())
            
            from app.api.db import now
            conn.execute(
                "INSERT INTO datasets (id, filename, path, sha256, created_at) VALUES (?, ?, ?, ?, ?)",
                (ds_id, f"hf:{dataset_name}", jsonl_path, digest, now()),
            )
            conn.commit()
            
            # Get recommendations and apply
            recommendations = estimate_training_params(len(examples))
            
            final_steps = steps or recommendations["recommended_steps"]
            final_batch_size = batch_size or recommendations["recommended_batch_size"]
            final_checkpoint_every = checkpoint_every or recommendations["recommended_checkpoint_every"]
            final_learning_rate = learning_rate or recommendations["recommended_learning_rate"]
            
            # Create training job
            job_id = str(uuid.uuid4())
            conn.execute(
                """INSERT INTO jobs
                   (id, base_model, rank, learning_rate, steps, batch_size, checkpoint_every, dataset_id,
                    status, step, loss, created_at, started_at, ended_at, error, cancelled,
                    resume_checkpoint_path, final_checkpoint_path, sampler_path)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, 0, ?, NULL, NULL)""",
                (job_id, base_model, rank, final_learning_rate, final_steps, final_batch_size,
                 final_checkpoint_every, ds_id, "queued", 0, None, now(), None),
            )
            conn.commit()
            
            return {
                "job_id": job_id,
                "dataset_id": ds_id,
                "source": f"huggingface:{dataset_name}",
                "num_examples": info.num_examples,
                "training_config": {
                    "base_model": base_model,
                    "rank": rank,
                    "learning_rate": final_learning_rate,
                    "steps": final_steps,
                    "batch_size": final_batch_size,
                    "checkpoint_every": final_checkpoint_every
                },
                "message": "Dataset imported and training job created. Start the worker to begin training."
            }
            
        except ValueError as e:
            return _error_response(str(e), 400)
        except Exception as e:
            return _error_response(f"Failed to import dataset and create job: {e}", 500)
