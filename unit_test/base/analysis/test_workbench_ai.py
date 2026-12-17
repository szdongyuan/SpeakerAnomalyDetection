"""Run native ONNX tests outside a Qt process, just like the station workers."""

from pathlib import Path
import subprocess
import sys


def test_station_inference_in_isolated_process():
    subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "--tb=short", str(Path(__file__).with_name("workbench_ai_cases.py"))],
        check=True, timeout=120,
    )
