# Streaming generation from Ollama with asyncio (httpx).
#
# Ollama's /api/generate with "stream": true sends one JSON object per line: a piece of
# the answer in "response", and on the last line "done": true with token counts
# (prompt_eval_count, eval_count) and timings. The API forwards the pieces as Server-Sent
# Events while the answer is written.
#
# Cancelling: when the client goes away, the caller stops iterating; leaving the
# `async with` closes the HTTP connection, and Ollama stops generating for a closed request.
#
# Same options as src/generation/llm.generate (model, temperature, context size), so a
# streamed answer is produced exactly like a non-streamed one.

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

import config.settings as cfg
from src.generation import llm

# Tests put an httpx.MockTransport here; None = the real network
transport: httpx.AsyncBaseTransport | None = None


async def stream_generate(prompt: str) -> AsyncIterator[dict]:
    """Yields {"text": piece} for every piece, then {"done": True, "prompt_tokens", "output_tokens",
    "eval_ms"}. Raises RuntimeError when Ollama is unreachable or answers with an error."""
    llm.calls += 1
    payload = {
        "model": llm.MODEL_NAME,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": cfg.LLM_TEMPERATURE, "num_ctx": cfg.LLM_NUM_CTX},
    }
    timeout = httpx.Timeout(cfg.LLM_TIMEOUT, connect=5.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            async with client.stream("POST", cfg.OLLAMA_URL, json=payload) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Ollama error {response.status_code}: {body[:300]}")
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    if data.get("response"):
                        yield {"text": data["response"]}
                    if data.get("done"):
                        yield {
                            "done": True,
                            "prompt_tokens": data.get("prompt_eval_count"),
                            "output_tokens": data.get("eval_count"),
                            "eval_ms": round(data.get("eval_duration", 0) / 1e6, 1),
                        }
                        return
    except httpx.ConnectError as e:
        raise RuntimeError("Can't reach Ollama. Is it installed and running?") from e
    except httpx.TimeoutException as e:
        raise RuntimeError(f"Ollama did not answer within {cfg.LLM_TIMEOUT} s") from e
