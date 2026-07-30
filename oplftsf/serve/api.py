"""
Async FastAPI application providing OpenAI-compatible endpoints,
adapter management, fine-tuning submission, and Prometheus observability metrics.
"""

import json
import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from pathlib import Path

from fastapi.staticfiles import StaticFiles

# React Production Dist or Static Fallback
FRONTEND_DIST = Path(__file__).parent.parent.parent / "frontend" / "dist"
STATIC_FILE = Path(__file__).parent / "static" / "index.html"
from pydantic import BaseModel, Field

from oplftsf.config.schema import ServingConfig, FineTuningConfig, DatasetConfig
from oplftsf.serve.engine import ServingEngine
from oplftsf.finetune.trainer import QLoRATrainer
from oplftsf.finetune.dataset import DatasetPipeline
from oplftsf.metrics.collector import MetricsCollector


class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: system, user, or assistant")
    content: str = Field(..., description="Message content text")


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="default", description="Model ID or registered adapter name")
    messages: List[ChatMessage] = Field(..., description="Chat message history")
    max_tokens: int = Field(default=128, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    stream: bool = Field(default=False, description="Enable Server-Sent Events (SSE) streaming")


class CompletionRequest(BaseModel):
    model: str = Field(default="default", description="Model ID or registered adapter name")
    prompt: str = Field(..., description="Text prompt for completion")
    max_tokens: int = Field(default=128, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    stream: bool = Field(default=False, description="Enable Server-Sent Events (SSE) streaming")


class AdapterLoadRequest(BaseModel):
    adapter_id: str = Field(..., description="Unique adapter name")
    path: Optional[str] = Field(None, description="Optional custom directory path to adapter weights")


class FineTuneSubmitRequest(BaseModel):
    job_name: str
    train_file: str
    base_model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    r: int = 16
    num_train_epochs: float = 3.0


def create_app(config: Optional[ServingConfig] = None) -> FastAPI:
    """Factory creating configured FastAPI web application."""
    srv_config = config or ServingConfig()
    engine = ServingEngine(srv_config)
    metrics = MetricsCollector()

    app = FastAPI(
        title="On-Prem LLM Fine-Tuning & Serving Framework (oplftsf)",
        description="Standardized QLoRA & vLLM Serving Engine with Dynamic Adapter Swapping",
        version="0.1.0"
    )

    @app.middleware("http")
    async def record_metrics_middleware(request: Request, call_next):
        start_t = time.perf_counter()
        response = await call_next(request)
        latency = time.perf_counter() - start_t
        metrics.record_request(
            endpoint=request.url.path,
            status_code=response.status_code,
            duration_seconds=latency
        )
        return response

    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/")
    async def serve_ui():
        if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
            return FileResponse(FRONTEND_DIST / "index.html")
        return FileResponse(STATIC_FILE)

    @app.get("/health")
    async def health_check():
        return {
            "status": "HEALTHY",
            "active_adapters": engine.adapter_manager.list_active_adapters(),
            "vllm_available": engine.is_vllm_available
        }

    @app.get("/v1/models")
    async def list_models():
        active = engine.adapter_manager.list_active_adapters()
        models_data = [
            {"id": srv_config.base_model_path, "object": "model", "owned_by": "system", "type": "base_model"}
        ]
        for adapter_id in active:
            models_data.append({
                "id": adapter_id,
                "object": "model",
                "owned_by": "user",
                "type": "lora_adapter"
            })
        return {"object": "list", "data": models_data}

    @app.get("/v1/adapters")
    async def list_adapters():
        mem_savings = engine.adapter_manager.calculate_memory_savings()
        return {
            "active_adapters": engine.adapter_manager.list_active_adapters(),
            "cache_stats": {
                "hits": engine.adapter_manager.cache_hits,
                "misses": engine.adapter_manager.cache_misses,
                "total_swaps": engine.adapter_manager.total_swaps,
            },
            "memory_footprint": mem_savings
        }

    @app.post("/v1/adapters/load")
    async def load_adapter(req: AdapterLoadRequest):
        meta = engine.adapter_manager.load_adapter(req.adapter_id, req.path)
        metrics.record_adapter_swap()
        return {"status": "SUCCESS", "metadata": meta}

    @app.post("/v1/adapters/unload")
    async def unload_adapter(adapter_id: str):
        unloaded = engine.adapter_manager.unload_adapter(adapter_id)
        if not unloaded:
            raise HTTPException(status_code=404, detail=f"Adapter '{adapter_id}' not found in active cache.")
        return {"status": "SUCCESS", "message": f"Adapter '{adapter_id}' unloaded."}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        # Format messages into single prompt
        prompt_lines = [f"{msg.role.upper()}: {msg.content}" for msg in req.messages]
        prompt = "\n".join(prompt_lines)

        adapter_id = req.model if req.model != "default" and req.model != srv_config.base_model_path else None

        if req.stream:
            async def event_generator():
                async for chunk in engine.generate_stream(
                    prompt=prompt,
                    adapter_id=adapter_id,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature
                ):
                    data = {
                        "choices": [{"delta": {"content": chunk}, "finish_reason": None}]
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_generator(), media_type="text/event-stream")

        result = await engine.generate_completion(
            prompt=prompt,
            adapter_id=adapter_id,
            max_tokens=req.max_tokens,
            temperature=req.temperature
        )

        return {
            "id": result["id"],
            "object": "chat.completion",
            "created": result["created"],
            "model": result["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result["choices"][0]["text"]
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": result["usage"]
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        adapter_id = req.model if req.model != "default" and req.model != srv_config.base_model_path else None
        result = await engine.generate_completion(
            prompt=req.prompt,
            adapter_id=adapter_id,
            max_tokens=req.max_tokens,
            temperature=req.temperature
        )
        return result

    @app.post("/v1/fine-tune/jobs")
    async def submit_fine_tune_job(req: FineTuneSubmitRequest, background_tasks: BackgroundTasks):
        def run_ft():
            ds_cfg = DatasetConfig(train_file=req.train_file)
            ds_pipeline = DatasetPipeline(ds_cfg)
            records = ds_pipeline.load_dataset(req.train_file)

            ft_cfg = FineTuningConfig(
                job_name=req.job_name,
                base_model_id=req.base_model_id,
                r=req.r,
                num_train_epochs=req.num_train_epochs
            )
            trainer = QLoRATrainer(ft_cfg)
            trainer.train(records)

        background_tasks.add_task(run_ft)
        return {
            "status": "SUBMITTED",
            "job_name": req.job_name,
            "message": "Fine-tuning job launched in background."
        }

    @app.get("/metrics")
    async def prometheus_metrics():
        mem_savings = engine.adapter_manager.calculate_memory_savings()
        sched_stats = engine.scheduler.get_scheduler_stats()
        return metrics.generate_metrics_response(mem_savings, sched_stats)

    return app
