"""Run retrieval, sensitivity analysis and consistency checks, then build the viewer."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for params in (["prepare.py"], ["evaluate.py"], ["sensitivity.py"], ["-m","unittest","-v"], ["explore.py"]):
        subprocess.run([sys.executable, "-X", "utf8", "-u", *params], cwd=root, check=True)
