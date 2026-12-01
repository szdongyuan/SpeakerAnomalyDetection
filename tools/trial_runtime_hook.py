"""Keep the explicitly separate trial bundle's legacy directory behavior."""

import os
from pathlib import Path
import sys

os.environ["SPEAKER_TRIAL_MODE"] = "1"
os.environ["SPEAKER_DATA_ROOT"] = str(Path(sys.executable).resolve().parent)
