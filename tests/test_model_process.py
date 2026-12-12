"""Exercise both subprocess adapters without model weights."""

import subprocess
import sys

import numpy as np
import pytest

from ink_sdk.adapters.ink9um import MAIN_MODULE, Ink9umAdapter
from ink_sdk.adapters.v8in import V8inAdapter
from ink_sdk.contracts import PreparedInput, RunContext, ScalePlan
from ink_sdk.errors import InkSDKError
from ink_sdk.profiles import ModelProfile
from ink_sdk.registry import get_profile


@pytest.fixture(params=["ink9um", "v8in"])
def predictor(request, tmp_path, monkeypatch):
    monkeypatch.setattr(ModelProfile, "verify_checkpoint", lambda self, models: tmp_path / "weights")
    if request.param == "ink9um":
        adapter = Ink9umAdapter()
        profile = get_profile("ink_9um@scrollprize-seed43-step75000")
        src = tmp_path / "vesuvius" / "src"
        script = src / "vesuvius" / "ink_detection" / "inference" / "infer.py"
        script.parent.mkdir(parents=True)
        (src / "vesuvius" / "__init__.py").touch()
        name = MAIN_MODULE
    else:
        adapter = V8inAdapter()
        profile = get_profile("v8in@ink-8um-v8in")
        (tmp_path / "ink8um").mkdir()
        monkeypatch.setenv("V8IN_CODE", str(tmp_path))
        script = tmp_path / "predict.py"
        name = str(script.resolve())
    script.touch()
    path = tmp_path / "prepared.zarr"
    path.mkdir()
    (path / "zarr.json").write_text("{}")
    prepared = PreparedInput(
        path=path, array=np.zeros((28, 8, 8), dtype=np.uint8), pixel_um=(9.6,) * 3,
        source=path, scale_plan=ScalePlan(9.6, 9.6, "native"),
    )

    def run(python=sys.executable):
        ctx = RunContext(villa=tmp_path, workdir=tmp_path, device="cpu", python=python)
        return adapter.run(prepared, profile, ctx)

    return run, script, name


def test_missing_interpreter(predictor, tmp_path):
    run, _, name = predictor
    missing = str(tmp_path / "missing-python")
    with pytest.raises(InkSDKError) as error:
        run(missing)
    assert isinstance(error.value.__cause__, FileNotFoundError)
    assert name in str(error.value) and missing in str(error.value)


def test_inference_timeout(predictor, monkeypatch):
    run, _, name = predictor

    def timed_out(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timed_out)
    with pytest.raises(InkSDKError, match="timed out") as error:
        run()
    assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
    assert error.value.__cause__.timeout == 6 * 3600
    assert name in str(error.value) and sys.executable in str(error.value)


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_bad_log_bytes_preserve_exit_and_diagnostic(predictor, stream):
    run, script, _ = predictor
    script.write_text(
        f"import sys\nsys.{stream}.buffer.write(b'\\xffbad input')\nraise SystemExit(7)\n"
    )
    with pytest.raises(InkSDKError, match="failed with exit 7: .*bad input"):
        run()
