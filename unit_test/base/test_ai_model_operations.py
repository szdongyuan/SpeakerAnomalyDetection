"""Exercise native ONNX operations in the same isolated boundary as production."""

from pathlib import Path
import subprocess
import sys


def test_native_model_operations_in_isolated_process():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "unit_test/ai_model_operations_cases.py",
         "-q", "-p", "no:cacheprovider", "--tb=short"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
