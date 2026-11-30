"""Compare exported Python ONNX Runtime and C++17 caption generation on real PNG."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from production import BOS, MAX_LEN, PAD, decode


def caption(bundle: Path, picture: Path) -> str:
    manifest = json.loads((bundle / "manifest.json").read_text())
    model = bundle / "captioner.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != manifest["model_sha256"]:
        raise ValueError("model hash mismatch")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    with Image.open(picture) as image:
        pixels = np.asarray(
            image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        ).copy()
    image_array = (pixels.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    prefix = np.full((1, MAX_LEN), PAD, dtype=np.int64)
    prefix[0, 0] = BOS
    for step in range(MAX_LEN - 1):
        logits = session.run(None, {"image": image_array, "prefix": prefix})[0]
        token = int(logits[0, step].argmax())
        prefix[0, step + 1] = token
        if token == 2:
            break
    return decode(prefix[0, 1:].tolist(), manifest["vocab"])


def verify(binary: Path, bundle: Path) -> None:
    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "sample.png"
        pixels = np.random.default_rng(33).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(pixels, mode="RGB").save(image_path)
        expected = caption(bundle, image_path)
        command = [
            str(binary.resolve()), "--bundle", str(bundle.resolve()),
            "--image", str(image_path),
        ]
        result = subprocess.run(command, text=True, capture_output=True, check=True)
        actual = json.loads(result.stdout)
        if actual["caption"] != expected or actual["benchmark"]["latency_p50_ms"] < 0:
            raise AssertionError(
                f"caption mismatch: C++={actual['caption']!r}, Python={expected!r}"
            )
        tampered = Path(directory) / "bad"
        tampered.mkdir()
        for name in ("manifest.json", "captioner.onnx"):
            (tampered / name).write_bytes((bundle / name).read_bytes())
        with (tampered / "captioner.onnx").open("ab") as stream:
            stream.write(b"tamper")
        command[2] = str(tampered)
        reject = subprocess.run(command, text=True, capture_output=True, check=False)
        if reject.returncode == 0 or "SHA256 mismatch" not in reject.stderr:
            raise AssertionError("C++ failed to reject corrupted captioner weights")
    print("Module 33 Python/C++ real PNG caption parity and SHA256 rejection: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    verify(args.binary, args.bundle)


if __name__ == "__main__":
    main()
