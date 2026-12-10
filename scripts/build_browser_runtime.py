"""Bundle the pinned Python runtime and its browser wheels for GitHub Pages."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

RUNTIME = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
CORE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip")
PACKAGES = ("numpy", "pyyaml", "fastapi", "httpx")


def fetch(filename: str) -> bytes:
    with urlopen(RUNTIME + filename, timeout=60) as response:
        return response.read()


def package_key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    lock = fetch("pyodide-lock.json")
    packages = {package_key(name): item for name, item in json.loads(lock)["packages"].items()}
    (output / "pyodide-lock.json").write_bytes(lock)
    assets: dict[str, str | None] = dict.fromkeys(CORE_FILES)
    pending = list(PACKAGES)
    while pending:
        package = packages[package_key(pending.pop())]
        filename = package["file_name"]
        if filename not in assets:
            if Path(filename).name != filename:
                raise ValueError(f"unexpected wheel filename: {filename}")
            assets[filename] = package["sha256"]
            pending.extend(package["depends"])

    def save(asset: tuple[str, str | None]) -> None:
        filename, checksum = asset
        data = fetch(filename)
        if checksum is not None and sha256(data).hexdigest() != checksum:
            raise ValueError(f"runtime checksum did not match for {filename}")
        (output / filename).write_bytes(data)

    with ThreadPoolExecutor(max_workers=6) as workers:
        for _ in workers.map(save, assets.items()):
            pass


if __name__ == "__main__":
    main()
