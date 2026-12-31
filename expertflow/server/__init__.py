"""ExpertFlow inference server: an OpenAI-compatible API subset over ``EngineProtocol``.

    from expertflow.server import create_app, serve, ServerSettings
    serve(engine)                      # blocking; binds 127.0.0.1:8000

Requires the ``server`` extra (fastapi, uvicorn, pydantic; prometheus_client optional). See docs/server.md.
"""
from .settings import ServerSettings

__all__ = ["ServerSettings", "create_app", "serve", "FakeEngine"]


def __getattr__(name):  # lazy: importing the package must not require fastapi
    if name == "create_app":
        from .app import create_app
        return create_app
    if name == "serve":
        from .serve import serve
        return serve
    if name == "FakeEngine":
        from .fake_engine import FakeEngine
        return FakeEngine
    raise AttributeError(name)
