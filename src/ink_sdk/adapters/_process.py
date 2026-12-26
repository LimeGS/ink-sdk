"""Subprocess handling shared by adapters that run an external predictor."""

import subprocess

from ..errors import InkSDKError


def run_predictor(
    command: list[str], name: str, *, env: dict[str, str] | None = None, cwd: str | None = None
) -> subprocess.CompletedProcess[str]:
    # The caller needs the exit status and logs, including for MPS batch retries.
    try:
        return subprocess.run(
            command, capture_output=True, text=True, errors="replace",
            timeout=6 * 3600, env=env, cwd=cwd,
        )
    except subprocess.TimeoutExpired as exc:
        raise InkSDKError(
            f"{name} timed out after {exc.timeout} seconds using {command[0]}"
        ) from exc
    except OSError as exc:
        raise InkSDKError(f"could not run {name} using {command[0]}: {exc}") from exc
