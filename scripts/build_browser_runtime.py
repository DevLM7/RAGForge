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
PACKAGES = ("numpy", "pyyaml", "fastapi", "httpx", "pypdf", "python-docx")
PARSER_WHEELS = (
    (
        "pypdf",
        "pypdf",
        "6.21.4",
        "https://files.pythonhosted.org/packages/3f/4b/77e8ad4ac42c9d93600f40541a50e9feb3a61d2bbee2d76f659346072051/pypdf-6.21.4-py3-none-any.whl",
        "33e4fb41ca352810eb4e9838aa0d82d6888a5f8bf682f43e99cce5faa666255c",
        (),
    ),
    (
        "python-docx",
        "docx",
        "1.2.0",
        "https://files.pythonhosted.org/packages/d0/00/1e03a4989fa5795da308cd774f05b704ace555a70f9bf9d3be057b680bcf/python_docx-1.2.0-py3-none-any.whl",
        "3fd478f3250fbbbfd3b94fe1e985955737c145627498896a8a6bf81f4baf66c7",
        ("lxml", "typing-extensions"),
    ),
)


def fetch(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def package_key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    lock = json.loads(fetch(RUNTIME + "pyodide-lock.json"))
    wheel_urls = {}
    for name, module, version, url, digest, dependencies in PARSER_WHEELS:
        filename = url.rsplit("/", 1)[-1]
        wheel_urls[filename] = url
        lock["packages"][name] = {
            "name": name,
            "version": version,
            "file_name": filename,
            "sha256": digest,
            "depends": dependencies,
            "imports": [module],
            "install_dir": "site",
            "package_type": "package",
        }
    packages = {package_key(name): item for name, item in lock["packages"].items()}
    (output / "pyodide-lock.json").write_text(json.dumps(lock), encoding="utf-8")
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
        data = fetch(wheel_urls.get(filename, RUNTIME + filename))
        if checksum is not None and sha256(data).hexdigest() != checksum:
            raise ValueError(f"runtime checksum did not match for {filename}")
        (output / filename).write_bytes(data)

    with ThreadPoolExecutor(max_workers=6) as workers:
        for _ in workers.map(save, assets.items()):
            pass


if __name__ == "__main__":
    main()
