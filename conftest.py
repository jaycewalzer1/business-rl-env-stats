import sys
from pathlib import Path

# hackinject lives in hack_injection/, which is not installed as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "hack_injection"))
