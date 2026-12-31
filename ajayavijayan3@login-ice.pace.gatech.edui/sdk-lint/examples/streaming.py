"""Streaming: print tokens as they are generated, then cancel a second request part way through.

Prerequisites: ExpertFlow installed. Resources: default model (expertflow/tiny-random-moe, random and untrained,
no download) runs on CPU in seconds; its text is meaningless. Real models need GPUs; set EXPERTFLOW_MODEL.

Run:  python examples/streaming.py
"""
import os
import sys

from expertflow import Engine, GenerationConfig

MODEL = os.environ.get("EXPERTFLOW_MODEL", "expertflow/tiny-random-moe")


def main():
    with Engine.from_pretrained(MODEL) as engine:
        for event in engine.stream("Once upon a time", GenerationConfig(max_new_tokens=24, temperature=0.8, seed=0)):
            sys.stdout.write(event.text)
            sys.stdout.flush()
            if event.finished:
                print(f"\n[finished: {event.finish_reason}]")

        # cancellation: the last event of a cancelled request has finish_reason "cancelled"
        events = []
        for event in engine.stream("A very long story", GenerationConfig(max_new_tokens=500), request_id="story"):
            events.append(event)
            if len(events) == 5:
                engine.cancel("story")
        print(f"cancelled after {sum(e.token_id >= 0 for e in events)} tokens: {events[-1].finish_reason}")


if __name__ == "__main__":
    main()
