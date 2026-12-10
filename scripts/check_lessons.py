"""Run all Python lesson examples and, optionally, execute their notebooks."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", action="store_true")
    opts = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    examples = sorted((root / "docs" / "learn").glob("*/example.py"))
    if len(examples) != 18:
        raise RuntimeError(f"expected 18 examples, found {len(examples)}")
    for example in examples:
        print(example.parent.name, flush=True)
        subprocess.run([sys.executable, str(example)], cwd=root, check=True)
        if opts.notebooks:
            import nbformat
            from nbclient import NotebookClient

            notebook = nbformat.read(example.with_name("lesson.ipynb"), as_version=4)
            NotebookClient(notebook, timeout=60, kernel_name="python3").execute(cwd=root)
    print(f"Verified {len(examples)} lessons" + (" and notebooks" if opts.notebooks else ""))


if __name__ == "__main__":
    main()
