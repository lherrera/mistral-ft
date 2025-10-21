"""Minimal Groq retry helper using httpx."""

import asyncio
import random
from typing import Any, Dict

import httpx


async def call_with_retry(payload: Dict[str, Any], max_attempts: int = 5) -> httpx.Response:
    backoff = 0.5
    async with httpx.AsyncClient(timeout=None) as client:
        for attempt in range(1, max_attempts + 1):
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": "Bearer $GROQ_API_KEY"},
                json=payload,
            )
            if resp.status_code < 500 and resp.status_code != 429:
                resp.raise_for_status()
                return resp

            retry_after = float(resp.headers.get("retry-after", backoff))
            sleep_for = retry_after if resp.status_code == 429 else backoff
            jitter = random.uniform(0, 0.25 * sleep_for)
            await asyncio.sleep(sleep_for + jitter)
            backoff = min(backoff * 2, 8)
            print(f"Retrying attempt {attempt} due to {resp.status_code}")

    raise RuntimeError("Exceeded retry budget")


if __name__ == "__main__":
    asyncio.run(call_with_retry({"model": "mixtral-8x7b-32768", "messages": [{"role": "user", "content": "ping"}]}))
