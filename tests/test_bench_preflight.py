import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from expertflow.bench import cli, offline, workload


class TestBenchPreflight(unittest.TestCase):
    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli.main(["offline", "--model", "test", *args])

    def test_worker_only_closes(self):
        worker = Mock(is_main_process=False)
        with patch.object(cli, "_make_engine", return_value=worker), patch.object(cli, "export") as output, \
                patch.object(offline, "run") as run:
            self.assertEqual(self.invoke("--out", "unused", "--dispatch", "primary,local"), 0)
            worker.close.assert_called_once()
            run.assert_not_called()
            output.assert_not_called()

    def test_preflight_only(self):
        with patch.object(cli, "_make_engine") as factory:
            self.assertEqual(self.invoke("--preflight"), 0)
            factory.assert_not_called()

    def test_preflight_rejects(self):
        for args in (("--placement", "prefix"), ("--dispatch", "local,local"), ("--dispatch", ","),
                     ("--exec-mode", "batch", "--rate", "1")):
            with self.assertRaises(SystemExit):
                self.invoke("--preflight", *args)

    def test_calibration(self):
        with tempfile.TemporaryDirectory() as td:
            file = str(Path(td) / "fit.npy")
            args = ["--preflight", "--placement", "prefix", "--expert-load", file]
            for bad in (np.array([1]), np.array([[np.nan]]), np.array([[-1]])):
                np.save(file, bad)
                with self.assertRaises(SystemExit):
                    self.invoke(*args)
            np.save(file, np.ones((2, 8)))
            self.assertEqual(self.invoke(*args), 0)

    def test_missing_terminal(self):
        class Engine:
            def generate(self, *args, **kwargs):
                raise AssertionError("unexpected generate")

            def stream(self, *args, **kwargs):
                yield SimpleNamespace(token_id=1, finished=False)
        records, _ = offline.run(Engine(), workload.fixed(1, 3))
        self.assertIn("incomplete", records[0]["error"])

    def test_short_batch(self):
        eng = Mock()
        eng.config.max_batch_size = 2
        eng.generate.return_value = []
        with self.assertRaisesRegex(ValueError, "response count"):
            offline._run_batch(eng, workload.fixed(2, 2), ["a", "b"], [1, 1], 0, 1, 0)
