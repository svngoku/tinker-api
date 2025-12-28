import json

from robyn import Response, jsonify

from app.worker.tinker_runner import run_sampling_async, run_compute_logprobs_async


def _error_response(message: str, status_code: int) -> Response:
    return Response(
        status_code=status_code,
        description=jsonify({"error": message}),
        headers={"Content-Type": "application/json"}
    )


def register_routes(app, require_auth):
    @app.post("/v1/sampling")
    async def sample(request):
        err = require_auth(request)
        if err:
            return err

        body = request.body if isinstance(request.body, dict) else json.loads(request.body)
        model_path = body.get("model_path")
        prompt = body.get("prompt")
        
        if not model_path:
            return _error_response("model_path is required", 400)
        if not prompt:
            return _error_response("prompt is required", 400)
        if "sampler_weights" not in model_path:
            return _error_response(
                "Invalid model_path. Must use a 'sampler_weights' path (not 'weights'). "
                "Use the sampler_path from job status, not final_checkpoint_path.", 400
            )
        
        max_tokens = int(body.get("max_tokens", 128))
        temperature = float(body.get("temperature", 0.0))
        num_samples = int(body.get("num_samples", 1))
        stop = body.get("stop", [])

        try:
            out = await run_sampling_async(
                model_path=model_path, prompt=prompt,
                max_tokens=max_tokens, temperature=temperature,
                num_samples=num_samples, stop=stop
            )
            return out
        except Exception as e:
            return _error_response(f"Sampling error: {e}", 500)

    @app.post("/v1/logprobs")
    async def logprobs(request):
        err = require_auth(request)
        if err:
            return err

        body = request.body if isinstance(request.body, dict) else json.loads(request.body)
        model_path = body.get("model_path")
        prompt = body.get("prompt")
        
        if not model_path:
            return _error_response("model_path is required", 400)
        if not prompt:
            return _error_response("prompt is required", 400)
        
        try:
            out = await run_compute_logprobs_async(model_path=model_path, prompt=prompt)
            return out
        except Exception as e:
            return _error_response(f"Logprobs error: {e}", 500)
