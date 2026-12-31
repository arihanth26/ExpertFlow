"""Call a local ExpertFlow server with the official OpenAI Python client (pip install openai).

Start a server first, for example the deterministic fake engine (no model, no GPU):

    python -m expertflow.server --fake                       # serves expertflow/fake-echo on 127.0.0.1:8000
    python examples/openai_client.py

or a real model:

    python -m expertflow.server --model Qwen/Qwen3-30B-A3B-Instruct-2507
    python examples/openai_client.py --model Qwen/Qwen3-30B-A3B-Instruct-2507

Only a subset of the OpenAI API is supported; see docs/server.md. Unsupported parameters are rejected with HTTP 400.
"""
from __future__ import annotations

import argparse
import os

from openai import BadRequestError, OpenAI


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None, help="default: the first model from /v1/models")
    args = ap.parse_args()
    # The local server needs a key only if it was started with one; the client always sends something.
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("EXPERTFLOW_API_KEY", "unused"), max_retries=0)
    model = args.model or client.models.list().data[0].id
    print("model:", model)

    # chat completion
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "In one sentence, what is a mixture-of-experts model?"}],
        max_tokens=64, temperature=0)
    print("\nchat:", r.choices[0].message.content)
    print("finish_reason:", r.choices[0].finish_reason, "| usage:", r.usage)

    # streaming chat with a usage chunk at the end
    print("\nstreaming: ", end="", flush=True)
    stream = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Count from one to five."}], max_tokens=32,
        temperature=0, stream=True, stream_options={"include_usage": True})
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
        if chunk.usage:
            print("\nusage:", chunk.usage)

    # legacy completions with a stop sequence and a seed
    r = client.completions.create(model=model, prompt="The capital of France is", max_tokens=16, temperature=0.7,
                                  seed=1234, stop=["\n"])
    print("\ncompletion:", repr(r.choices[0].text))

    # unsupported parameters fail loudly instead of being ignored
    try:
        client.chat.completions.create(model=model, messages=[{"role": "user", "content": "hi"}], n=2)
    except BadRequestError as e:
        print("\nrejected as expected:", e.status_code, e.body)


if __name__ == "__main__":
    main()
