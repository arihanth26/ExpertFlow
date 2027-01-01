"""Build optional CPU replay accelerator on Linux in the current checkout."""
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[1] / "expertflow"
target = root / ("_predict_cpu" + sysconfig.get_config_var("EXT_SUFFIX"))
with tempfile.TemporaryDirectory(dir=root) as tmp:
    output = Path(tmp) / target.name
    subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-O3", "-std=c11", "-fPIC", "-shared",
                    "-fno-fast-math", "-ffp-contract=off", "-I" + sysconfig.get_path("include"),
                    "-I" + np.get_include(), str(root / "_predict_cpu.c"), "-o", str(output)], check=True)
    os.replace(output, target)
