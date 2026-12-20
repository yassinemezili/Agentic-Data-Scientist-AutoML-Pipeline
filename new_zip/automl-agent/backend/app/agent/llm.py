import time

import httpx

from ..config import OLLAMA_BASE_URL, OLLAMA_MODEL


class LLMError(RuntimeError):
    pass


def chat(messages: list[dict], *, json_mode: bool = False, temperature: float = 0.1, timeout: float = 300.0) -> str:
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False,
               "options": {"temperature": temperature, "num_ctx": 8192}}
    if json_mode:
        payload["format"] = "json"
    last = None
    for attempt in range(3):
        try:
            r = httpx.post(f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except httpx.HTTPStatusError as e:
            raise LLMError(f"Ollama error {e.response.status_code}: {e.response.text[:200]}") from e
        except (httpx.TransportError, KeyError, ValueError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise LLMError(
        f"Cannot reach Ollama at {OLLAMA_BASE_URL} ({type(last).__name__}). "
        "Check that it is running and that OLLAMA_MODEL is pulled."
    )
