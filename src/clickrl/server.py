"""Run a model in llama.cpp's llama-server and send it image questions."""

import asyncio
import base64
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import aiohttp

PORT = 8931
URL = f"http://127.0.0.1:{PORT}"
SLOTS = 4  # questions answered in parallel
STARTUP_SECONDS = 120


class Question(NamedTuple):
    key: Any
    image: bytes
    mime: str
    prompt: str


@contextmanager
def llama_server(model: Path, mmproj: Path, context_per_slot: int) -> Iterator[None]:
    log_path = Path("outputs/llama-server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "llama-server",
        *("--model", str(model)),
        *("--mmproj", str(mmproj)),
        *("--ctx-size", str(SLOTS * context_per_slot)),
        *("--parallel", str(SLOTS)),
        *("--n-gpu-layers", "99"),
        *("--image-min-tokens", "64"),
        *("--image-max-tokens", "16384"),
        *("--host", "127.0.0.1"),
        *("--port", str(PORT)),
        "--jinja",
    ]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(process, log_path)
            yield
        finally:
            process.kill()
            process.wait()


def wait_until_ready(process: subprocess.Popen, log_path: Path) -> None:
    for _ in range(STARTUP_SECONDS):
        if process.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{URL}/health")
            return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(1)
    raise RuntimeError(f"llama-server did not start; see {log_path}")


def ask_all(
    questions: Iterable[Question], max_tokens: int, on_answer: Callable[[Any, str, str], None]
) -> int:
    """Ask every question with greedy decoding, calling on_answer(key, text, finish_reason).

    Returns the number of questions that failed. Their on_answer is never called.
    """
    return asyncio.run(_ask_all(iter(questions), max_tokens, on_answer))


async def _ask_all(
    questions: Iterator[Question], max_tokens: int, on_answer: Callable[[Any, str, str], None]
) -> int:
    failures = 0

    async def worker(session: aiohttp.ClientSession) -> None:
        nonlocal failures
        for question in questions:  # the workers share one iterator
            try:
                text, finish_reason = await _ask(session, question, max_tokens)
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                failures += 1
                print(f"{question.key} failed: {error!r}", file=sys.stderr)
            else:
                on_answer(question.key, text, finish_reason)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        await asyncio.gather(*(worker(session) for _ in range(SLOTS)))
    return failures


async def _ask(
    session: aiohttp.ClientSession, question: Question, max_tokens: int
) -> tuple[str, str]:
    image_url = f"data:{question.mime};base64,{base64.b64encode(question.image).decode()}"
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": question.prompt},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with session.post(f"{URL}/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        choice = (await response.json())["choices"][0]
    return choice["message"]["content"] or "", choice["finish_reason"]
