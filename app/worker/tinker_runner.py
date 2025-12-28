import json
import time
import numpy as np
import tinker
from tinker import types


def list_supported_models():
    service_client = tinker.ServiceClient()
    caps = service_client.get_server_capabilities()
    return [m.model_name for m in caps.supported_models]


def _submit_and_await(coro):
    import asyncio
    async def _run():
        fut = await coro
        return await fut
    return asyncio.run(_run())


def _process_record(obj: dict, tokenizer, prompt_template: str, input_key="input", output_key="output") -> types.Datum:
    prompt = prompt_template.format(**{**obj, "input": obj.get(input_key), "output": obj.get(output_key)})
    completion = " " + str(obj.get(output_key, "")) + "\n\n"

    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    prompt_weights = [0.0] * len(prompt_tokens)

    completion_tokens = tokenizer.encode(completion, add_special_tokens=False)
    completion_weights = [1.0] * len(completion_tokens)

    tokens = prompt_tokens + completion_tokens
    weights = prompt_weights + completion_weights

    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]
    weights = weights[1:]

    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs=dict(weights=weights, target_tokens=target_tokens),
    )


def _load_batch(jsonl_path: str, tokenizer, batch_size: int, step: int, prompt_template: str):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("Empty JSONL")

    if batch_size <= 0 or batch_size >= len(rows):
        sel = rows
    else:
        start = (step * batch_size) % len(rows)
        sel = (rows[start:start+batch_size] + rows[:max(0, (start+batch_size)-len(rows))])

    return [_process_record(o, tokenizer, prompt_template) for o in sel]


def _compute_weighted_loss(fwdbwd_result, processed):
    # Try to use the built-in loss:sum if available
    if hasattr(fwdbwd_result, 'loss_fn_outputs'):
        outputs = fwdbwd_result.loss_fn_outputs
        # Check if it's a list of outputs (one per datum) or a single dict
        if isinstance(outputs, list):
            # Sum up loss:sum from each output if available
            total_loss = 0.0
            count = 0
            for out in outputs:
                if isinstance(out, dict) and "loss:sum" in out:
                    total_loss += float(out["loss:sum"])
                    count += 1
                elif isinstance(out, dict) and "logprobs" in out:
                    # Fallback: compute from logprobs
                    lp = out["logprobs"]
                    if hasattr(lp, 'tolist'):
                        lp = lp.tolist()
                    if isinstance(lp, (list, np.ndarray)) and len(lp) > 0:
                        total_loss += -float(np.mean(lp))
                        count += 1
            return total_loss / max(count, 1)
        elif isinstance(outputs, dict):
            # Single dict output
            if "loss:sum" in outputs:
                return float(outputs["loss:sum"])
            elif "logprobs" in outputs:
                lp = outputs["logprobs"]
                if hasattr(lp, 'tolist'):
                    lp = lp.tolist()
                if isinstance(lp, (list, np.ndarray)) and len(lp) > 0:
                    return -float(np.mean(lp))
    
    # Ultimate fallback: compute manually from processed data
    try:
        all_logprobs = []
        all_weights = []
        for out, ex in zip(fwdbwd_result.loss_fn_outputs, processed):
            lp = out.get("logprobs", [])
            if hasattr(lp, 'tolist'):
                lp = lp.tolist()
            if isinstance(lp, (list, np.ndarray)):
                lp = np.atleast_1d(lp)
                all_logprobs.extend(lp)
            w = ex.loss_fn_inputs.get("weights", [])
            if hasattr(w, 'tolist'):
                w = w.tolist()
            if isinstance(w, (list, np.ndarray)):
                w = np.atleast_1d(w)
                all_weights.extend(w)
        
        if all_logprobs and all_weights:
            logprobs = np.array(all_logprobs)
            weights = np.array(all_weights)
            denom = float(weights.sum()) if float(weights.sum()) > 0 else 1.0
            return float(-np.dot(logprobs, weights) / denom)
    except Exception:
        pass
    
    return 0.0  # Default fallback


def run_training_job(conn, job_id: str):
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not job:
        return

    ds = conn.execute("SELECT * FROM datasets WHERE id=?", (job["dataset_id"],)).fetchone()
    if not ds:
        conn.execute("UPDATE jobs SET status=?, error=?, ended_at=? WHERE id=?",
                     ("failed", "dataset not found", time.time(), job_id))
        conn.commit()
        return

    base_model = job["base_model"]
    rank = int(job["rank"])
    lr = float(job["learning_rate"])
    steps = int(job["steps"])
    batch_size = int(job["batch_size"])
    checkpoint_every = int(job["checkpoint_every"])
    resume_path = job["resume_checkpoint_path"]
    jsonl_path = ds["path"]

    conn.execute("UPDATE jobs SET status=?, started_at=? WHERE id=?", ("running", time.time(), job_id))
    conn.commit()

    try:
        import asyncio

        async def train_async():
            service_client = tinker.ServiceClient()
            training_client = await service_client.create_lora_training_client_async(
                base_model=base_model, rank=rank
            )

            if resume_path:
                fut = await training_client.load_state_with_optimizer_async(resume_path)
                await fut

            tokenizer = training_client.get_tokenizer()
            prompt_template = "Input: {input}\nOutput:"

            for step in range(steps):
                row = conn.execute("SELECT cancelled FROM jobs WHERE id=?", (job_id,)).fetchone()
                if row and int(row["cancelled"]) == 1:
                    conn.execute("UPDATE jobs SET status=?, ended_at=? WHERE id=?", ("cancelled", time.time(), job_id))
                    conn.commit()
                    return

                batch = _load_batch(jsonl_path, tokenizer, batch_size, step, prompt_template)

                fwd_future = await training_client.forward_backward_async(batch, "cross_entropy")
                opt_future = await training_client.optim_step_async(types.AdamParams(learning_rate=lr))

                fwd_res = await fwd_future
                _ = await opt_future

                loss = _compute_weighted_loss(fwd_res, batch)
                conn.execute("UPDATE jobs SET step=?, loss=? WHERE id=?", (step + 1, loss, job_id))
                conn.commit()

                if checkpoint_every > 0 and (step + 1) % checkpoint_every == 0:
                    name = f"{job_id}-step{step+1}"
                    save_future = await training_client.save_state_async(name)
                    save_res = await save_future
                    conn.execute(
                        "INSERT OR REPLACE INTO checkpoints (job_id, name, path, created_at) VALUES (?, ?, ?, ?)",
                        (job_id, name, save_res.path, time.time()),
                    )
                    conn.commit()

            final_name = f"{job_id}-final"
            save_future = await training_client.save_state_async(final_name)
            final_res = await save_future

            sampler_future = await training_client.save_weights_for_sampler_async(f"{job_id}-sampler")
            sampler_res = await sampler_future

            conn.execute(
                "UPDATE jobs SET status=?, ended_at=?, final_checkpoint_path=?, sampler_path=? WHERE id=?",
                ("succeeded", time.time(), final_res.path, sampler_res.path, job_id),
            )
            conn.execute(
                "INSERT OR REPLACE INTO checkpoints (job_id, name, path, created_at) VALUES (?, ?, ?, ?)",
                (job_id, final_name, final_res.path, time.time()),
            )
            conn.commit()

        asyncio.run(train_async())

    except Exception as e:
        conn.execute("UPDATE jobs SET status=?, error=?, ended_at=? WHERE id=?",
                     ("failed", repr(e), time.time(), job_id))
        conn.commit()


def run_sampling(model_path: str, prompt: str, max_tokens: int, temperature: float, num_samples: int, stop=None):
    stop = stop or []
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(model_path=model_path)

    training_client = service_client.create_lora_training_client(base_model=list_supported_models()[0], rank=1)
    tok = training_client.get_tokenizer()

    model_input = types.ModelInput.from_ints(tok.encode(prompt))
    params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop)
    res = sampling_client.sample(prompt=model_input, num_samples=num_samples, sampling_params=params).result()

    return {"sequences": [{"text": tok.decode(seq.tokens), "tokens": seq.tokens} for seq in res.sequences]}


async def run_sampling_async(model_path: str, prompt: str, max_tokens: int, temperature: float, num_samples: int, stop=None):
    stop = stop or []
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(model_path=model_path)

    # Get tokenizer using async method
    caps = await service_client.get_server_capabilities_async()
    base_model = caps.supported_models[0].model_name if caps.supported_models else "meta-llama/Llama-3.2-1B"
    training_client = await service_client.create_lora_training_client_async(base_model=base_model, rank=1)
    tok = training_client.get_tokenizer()

    model_input = types.ModelInput.from_ints(tok.encode(prompt))
    params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop)
    res = await sampling_client.sample_async(prompt=model_input, num_samples=num_samples, sampling_params=params)

    return {"sequences": [{"text": tok.decode(seq.tokens), "tokens": list(seq.tokens)} for seq in res.sequences]}


def run_compute_logprobs(model_path: str, prompt: str):
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(model_path=model_path)

    training_client = service_client.create_lora_training_client(base_model=list_supported_models()[0], rank=1)
    tok = training_client.get_tokenizer()
    model_input = types.ModelInput.from_ints(tok.encode(prompt))

    res = sampling_client.compute_logprobs(model_input).result()
    return {"prompt_logprobs": res.prompt_logprobs}


async def run_compute_logprobs_async(model_path: str, prompt: str):
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(model_path=model_path)

    # Get tokenizer using async method
    caps = await service_client.get_server_capabilities_async()
    base_model = caps.supported_models[0].model_name if caps.supported_models else "meta-llama/Llama-3.2-1B"
    training_client = await service_client.create_lora_training_client_async(base_model=base_model, rank=1)
    tok = training_client.get_tokenizer()
    model_input = types.ModelInput.from_ints(tok.encode(prompt))

    res = await sampling_client.compute_logprobs_async(model_input)
    return {"prompt_logprobs": list(res.prompt_logprobs) if res.prompt_logprobs else []}
