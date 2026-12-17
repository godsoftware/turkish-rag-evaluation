"""Run retrieval, sensitivity analysis and consistency checks, then build the viewer."""
import subprocess
import sys

from . import ROOT


def main():
    steps = [
        ("turkish_rag.retrieval.prepare",),
        ("turkish_rag.retrieval.evaluate",),
        ("turkish_rag.retrieval.sensitivity",),
        ("unittest", "discover", "-s", "tests", "-v"),
        ("turkish_rag.retrieval.explore",),
    ]
    for step in steps:
        subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", *step], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
