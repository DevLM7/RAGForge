"""Copy the browser inference runtime and bundle the pinned question-answering model."""

import hashlib
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen

REVISION = "7c9f69b7e6228375169a4553bcfa6639152e3a69"
MODEL_URL = f"https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX/resolve/{REVISION}/"
WEIGHTS = {
    "config.json": "c2321a2d8d4945ef0f26abfbb4aa9dded2a7ce14aa35bb8daa2eb94765629538",
    "tokenizer.json": "7b62d797c95d1563d3467f48daad0eca3e150f2d587e7e687b557c9ef1b25473",
    "tokenizer_config.json": "84a7845eb414a991a292bc75b709f5996589620e022188839e6a1362d1190c4d",
    "onnx/model_quantized.onnx": "4db70e7a019e32bf652fb9d30a5c24d18b6949fae2f1dd00d9fe6d43052b77cd",
}


def bundle(output: Path) -> None:
    for name, expected in WEIGHTS.items():
        target = output / "tinyroberta" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(MODEL_URL + name, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {name}")
        target.write_bytes(content)

    ort = Path(__file__).resolve().parents[1] / "frontend/node_modules/onnxruntime-web/dist"
    (output / "ort").mkdir(parents=True, exist_ok=True)
    for extension in ("mjs", "wasm"):
        name = f"ort-wasm-simd-threaded.{extension}"
        shutil.copyfile(ort / name, output / "ort" / name)
    (output / "NOTICE.txt").write_text(
        "TinyRoBERTa SQuAD2 by deepset\n"
        "https://huggingface.co/deepset/tinyroberta-squad2\n"
        "Quantized ONNX conversion by ONNX Community\n"
        f"https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX/tree/{REVISION}\n"
        "Creative Commons Attribution 4.0 International\n"
        "https://creativecommons.org/licenses/by/4.0/\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
