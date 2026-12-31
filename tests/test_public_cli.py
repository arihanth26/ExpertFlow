"""Public CLI (expertflow.public_cli): help texts, informational commands and generation on the tiny demo model."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from sdk_helpers import DEMO, use_cache  # noqa: E402

from expertflow.public_cli import build_parser, main  # noqa: E402

CPU = ["--device", "cpu"]


@pytest.fixture(autouse=True, scope="module")
def cache_dir(tmp_path_factory):
    return use_cache(tmp_path_factory.mktemp("efcache"))


def test_top_level_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("doctor", "generate", "serve", "benchmark", "inspect", "profile", "models", "version", "research"):
        assert cmd in out
    assert "random untrained" in out


@pytest.mark.parametrize("cmd", ["doctor", "generate", "inspect", "profile", "models", "version"])
def test_subcommand_help(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        main([cmd, "--help"])
    assert e.value.code == 0
    assert "usage: expertflow " + cmd in capsys.readouterr().out


def test_python_dash_m():
    r = subprocess.run([sys.executable, "-m", "expertflow", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "generate" in r.stdout


def test_version_and_models(capsys):
    assert main(["version", "--json"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["expertflow"] and v["torch"]
    assert main(["models", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    names = {r["name"] for r in rows}
    assert DEMO in names and "Qwen3-30B-A3B-Instruct-2507" in names
    assert all(r["verified"] for r in rows)
    assert main(["models"]) == 0
    assert "random" in capsys.readouterr().out.lower()


def test_doctor(capsys):
    assert main(["doctor", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert "cuda_available" in d and isinstance(d["recommendations"], list) and d["world_size"] == 1
    assert main(["doctor"]) == 0


def test_inspect_model_and_topology(capsys):
    assert main(["inspect", DEMO, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["experts"] == 8 and d["top_k"] == 2 and d["layers"] == 2 and d["moe_layers"] == 2
    assert d["expert_bytes_bf16"] == 3 * 32 * 16 * 2
    assert "random" in d["note"]
    assert main(["inspect", "topology"]) == 0
    assert main(["inspect", "topology", "--json"]) == 0


def test_generate_json_matches_api(capsys):
    assert main(["generate", "Hello", "--max-new-tokens", "6", "--json"] + CPU) == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    from expertflow import Engine, GenerationConfig
    with Engine.from_pretrained(DEMO, device="cpu") as e:
        want = e.generate("Hello", GenerationConfig(max_new_tokens=6))
    assert rec["token_ids"] == want.token_ids and rec["text"] == want.text
    assert rec["finish_reason"] in ("stop", "length")


def test_generate_stream_file_and_chat(tmp_path, capsys):
    assert main(["generate", "Hello", "--stream", "--max-new-tokens", "5"] + CPU) == 0
    err = capsys.readouterr().err
    assert "finish_reason=" in err and "random untrained" in err
    f = tmp_path / "prompts.txt"
    f.write_text("first prompt\n\n{\"prompt\": \"second prompt\"}\nthird\n")
    assert main(["generate", "--file", str(f), "--max-new-tokens", "3", "--json"] + CPU) == 0
    rows = [json.loads(l) for l in capsys.readouterr().out.strip().splitlines()]
    assert [r["prompt"] for r in rows] == ["first prompt", "second prompt", "third"]
    assert main(["generate", "Hi", "--chat", "--max-new-tokens", "3", "--json"] + CPU) == 0


def test_generate_errors(capsys):
    assert main(["generate", "Hello", "--dispatch", "bogus"] + CPU) == 2
    assert "ConfigError" in capsys.readouterr().err
    assert main(["generate"] + CPU) == 2


def test_profile(capsys):
    assert main(["profile", "--batch", "2", "--max-new-tokens", "3", "--json"] + CPU) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["completion_tokens"] >= 2 and d["forward_count"]["decode"] >= 1
    assert "router" in d["moe_phase_ms_rank0"] and "compute" in d["moe_phase_ms_rank0"]


def test_serve_and_benchmark_fallbacks(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "expertflow.server.serve", None)
    monkeypatch.setitem(sys.modules, "expertflow.bench.cli", None)
    assert main(["serve", "--port", "0"]) == 2
    assert "expertflow.server" in capsys.readouterr().err
    assert main(["benchmark", "--help"]) == 2
    assert "expertflow.bench" in capsys.readouterr().err


def test_serve_and_benchmark_forward_arguments(monkeypatch):
    import types
    seen = {}
    pkg_s, mod_s = types.ModuleType("expertflow.server"), types.ModuleType("expertflow.server.serve")
    mod_s.main = lambda argv: seen.setdefault("serve", argv) and 0
    pkg_b, mod_b = types.ModuleType("expertflow.bench"), types.ModuleType("expertflow.bench.cli")

    def bench(argv):
        seen["bench"] = argv
        raise SystemExit(3)
    mod_b.main = bench
    for k, v in {"expertflow.server": pkg_s, "expertflow.server.serve": mod_s, "expertflow.bench": pkg_b,
                 "expertflow.bench.cli": mod_b}.items():
        monkeypatch.setitem(sys.modules, k, v)
    args = ["--model", DEMO, "--host", "127.0.0.1", "--port", "9001", "--api-key-file", "k.txt"]
    assert main(["serve"] + args) == 0
    assert seen["serve"] == args
    assert main(["benchmark", "--help"]) == 3
    assert seen["bench"] == ["--help"]


def test_research_forwarding(capsys):
    assert main(["research", "--help"]) == 0
    assert "usage: ef" in capsys.readouterr().out


def test_parser_builds():
    assert build_parser().prog == "expertflow"
