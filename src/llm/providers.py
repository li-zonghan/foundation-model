"""One request function per provider, with the settings used for the paper.

    gpt       gpt-5.6-luna      OpenAI API      reasoning_effort "none", default temperature, request seed
    gemini    gemini-3.6-flash  Vertex AI       thinking budget 0, default temperature, request seed, JSON output
    deepseek  deepseek-flash    DeepSeek API    thinking disabled, temperature 0, JSON output (the API takes no seed)

API keys are read from the environment: OPENAI_API_KEY, DEEPSEEK_API_KEY, and for Vertex AI the usual Google
application credentials plus GOOGLE_CLOUD_PROJECT.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

MODELS = {"gpt": "gpt-5.6-luna", "gemini": "gemini-3.6-flash", "deepseek": "deepseek-flash"}
MAX_OUTPUT_TOKENS = 1500
TIMEOUT_SECONDS = 600
_clients: dict[str, Any] = {}


def call_gpt(messages: list[dict[str, str]], seed: int) -> str:
    if "gpt" not in _clients:
        from openai import OpenAI
        _clients["gpt"] = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=TIMEOUT_SECONDS)
    response = _clients["gpt"].chat.completions.create(
        model=MODELS["gpt"],
        messages=messages,
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        seed=seed,
        reasoning_effort="none",
    )
    return response.choices[0].message.content or ""


def call_gemini(messages: list[dict[str, str]], seed: int) -> str:
    from google import genai
    from google.genai import types
    if "gemini" not in _clients:
        _clients["gemini"] = genai.Client(
            vertexai=True,
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location="global",
            http_options=types.HttpOptions(api_version="v1", timeout=TIMEOUT_SECONDS * 1000),
        )
    # The system prompt is passed separately; assistant turns are called "model" turns.
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = [
        types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
        for m in messages if m["role"] != "system"
    ]
    response = _clients["gemini"].models.generate_content(
        model=MODELS["gemini"],
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            seed=seed,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    parts = response.candidates[0].content.parts or []
    return "".join(part.text or "" for part in parts if not getattr(part, "thought", False)).strip()


def call_deepseek(messages: list[dict[str, str]], seed: int) -> str:
    # The DeepSeek API has no seed field, so `seed` is not sent.
    payload = {
        "model": MODELS["deepseek"],
        "messages": messages,
        "stream": False,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        reply = json.load(response)
    return (reply["choices"][0]["message"].get("content") or "").strip()


CALL = {"gpt": call_gpt, "gemini": call_gemini, "deepseek": call_deepseek}
