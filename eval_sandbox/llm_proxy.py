"""宿主机白名单 LLM 转发代理。

作用：
1. 仅在宿主机持有真实的 TOKENDANCE_API_KEY，Docker 沙盒容器内完全不接触真实密钥；
2. 仅白名单放行 /v1/chat/completions 与 /v1/models，拒绝任何其他路径；
3. 原生支持 SSE 流式转发（适配 pi coding agent 的流式输出）。

启动方式：
    uv run python llm_proxy.py
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv(override=True)

UPSTREAM_BASE_URL = os.getenv(
    "TOKENDANCE_BASE_URL", "https://tokendance.space/gateway/v1"
).rstrip("/")
UPSTREAM_API_KEY = os.getenv("TOKENDANCE_API_KEY", "").strip()
PROXY_HOST = os.getenv("LLM_PROXY_HOST", "0.0.0.0")
PROXY_PORT = int(os.getenv("LLM_PROXY_PORT", "8787"))

ALLOWED_PATHS = {"/v1/chat/completions", "/v1/models"}
HOP_BY_HOP_HEADERS = {
    "host",
    "authorization",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "accept-encoding",
}

http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global http_client
    if not UPSTREAM_API_KEY or UPSTREAM_API_KEY == "sk-replace-me":
        raise RuntimeError(
            "未配置有效的 TOKENDANCE_API_KEY，请先在 eval_sandbox/.env 中填写。"
        )
    timeout = httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=15.0)
    http_client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
    try:
        yield
    finally:
        await http_client.aclose()


app = FastAPI(title="Pi Sandbox Allowlist LLM Proxy", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "upstream": UPSTREAM_BASE_URL}


@app.api_route("/{full_path:path}", methods=["GET", "POST"])
async def proxy_request(full_path: str, request: Request):
    path = f"/{full_path.lstrip('/')}"
    if path not in ALLOWED_PATHS:
        raise HTTPException(status_code=403, detail=f"Path not allowed by sandbox proxy: {path}")

    assert http_client is not None
    # 将 /v1/chat/completions 拼接到 UPSTREAM_BASE_URL（已含 /v1）
    suffix = path.removeprefix("/v1")
    target_url = f"{UPSTREAM_BASE_URL}{suffix}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }
    headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"

    body = await request.body()
    req = http_client.build_request(
        method=request.method,
        url=target_url,
        headers=headers,
        content=body,
    )
    upstream_resp = await http_client.send(req, stream=True)

    content_type = upstream_resp.headers.get("content-type", "application/json")
    if "text/event-stream" in content_type.lower():
        async def stream_generator() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            stream_generator(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        raw = await upstream_resp.aread()
    finally:
        await upstream_resp.aclose()

    try:
        return JSONResponse(
            status_code=upstream_resp.status_code,
            content=upstream_resp.json(),
        )
    except Exception:
        return StreamingResponse(
            iter([raw]),
            status_code=upstream_resp.status_code,
            media_type=content_type,
        )


if __name__ == "__main__":
    uvicorn.run(app, host=PROXY_HOST, port=PROXY_PORT, log_level="info")
