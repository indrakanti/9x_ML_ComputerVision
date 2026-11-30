#!/usr/bin/env python3
"""Reproducible educational CNN→GRU image-caption training and ONNX export.

Real CIFAR-10 images are paired with *templated* label captions. For human-written
captions, supply official COCO-style image directories and annotation JSON files.
These are distinct evaluation tasks; never report templated accuracy as COCO quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

MAX_LEN = 12
SIDE = 32
PAD, BOS, EOS, UNK = 0, 1, 2, 3
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def tokenize(text: str) -> list[str]:
    return [piece for piece in text.lower().replace(".", "").split() if piece]


def vocabulary(captions: list[str], max_vocab: int = 2048) -> list[str]:
    counts = Counter(piece for sentence in captions for piece in tokenize(sentence))
    return ["<pad>", "<bos>", "<eos>", "<unk>"] + [
        word for word, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ][: max_vocab - 4]


def encode(caption: str, mapping: dict[str, int]) -> list[int]:
    ids = [BOS] + [mapping.get(piece, UNK) for piece in tokenize(caption)[: MAX_LEN - 2]] + [EOS]
    return ids + [PAD] * (MAX_LEN - len(ids))


def decode(ids: list[int], vocab: list[str]) -> str:
    output = []
    for index in ids:
        if index == EOS:
            break
        if index not in (PAD, BOS) and 0 <= index < len(vocab):
            output.append(vocab[index])
    return " ".join(output)


class CaptionPairs(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, pairs: list[tuple[Path | None, str, int]], vocab: list[str]) -> None:
        self.pairs = pairs
        self.word_to_id = {word: i for i, word in enumerate(vocab)}

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        filename, sentence, label = self.pairs[index]
        if filename is None:
            image = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
            image[:, label * 3:label * 3 + 2, label % 3] = 240
            image[:, :, label % 3] += label
        else:
            with Image.open(filename) as source:
                image = np.asarray(
                    source.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
        pixels = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        return pixels, torch.tensor(encode(sentence, self.word_to_id), dtype=torch.long)


class Captioner(nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(32, hidden),
            nn.Tanh(),
        )
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=PAD)
        self.decoder = nn.GRU(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, vocab_size)

    def forward(self, image: Tensor, prefix: Tensor) -> Tensor:
        initial = self.encoder(image).unsqueeze(0)
        embedding = self.embedding(prefix)
        states, _ = self.decoder(embedding, initial)
        return self.output(states)


def pairs_for_split(
    dataset: str, root: Path, train: bool, count: int, seed: int,
    annotation: Path | None = None, images: Path | None = None,
) -> list[tuple[Path | None, str, int]]:
    if dataset == "synthetic":
        return [(None, f"a photo of a {CLASSES[i % 10]}", i % 10) for i in range(count)]
    if dataset == "cifar10":
        from torchvision.datasets import CIFAR10

        sample = CIFAR10(root=str(root), train=train, download=False)
        # Locate the original CIFAR images; samples are read through a small file cache.
        cache = root / ("caption_train" if train else "caption_test")
        cache.mkdir(parents=True, exist_ok=True)
        selected = np.random.default_rng(seed).permutation(len(sample))[:count]
        result = []
        for index in selected:
            picture, label = sample[int(index)]
            target = cache / f"{int(index)}.png"
            if not target.exists():
                picture.save(target)
            result.append((target, f"a photo of a {CLASSES[label]}", label))
        return result
    if dataset != "coco" or annotation is None or images is None:
        raise ValueError("COCO captions require --annotations and --images for each split")
    source = json.loads(annotation.read_text())
    images_by_id = {item["id"]: item["file_name"] for item in source["images"]}
    candidates = sorted(source["annotations"], key=lambda item: item["id"])
    selected = np.random.default_rng(seed).permutation(len(candidates))[:count]
    return [
        (images / images_by_id[candidates[int(i)]["image_id"]],
         str(candidates[int(i)]["caption"]), 0)
        for i in selected
    ]


def predict(model: Captioner, pixels: Tensor, vocab: list[str]) -> list[str]:
    model.eval()
    ids = torch.full((len(pixels), MAX_LEN), PAD, dtype=torch.long, device=pixels.device)
    ids[:, 0] = BOS
    with torch.inference_mode():
        for position in range(MAX_LEN - 1):
            scores = model(pixels, ids)
            next_token = scores[:, position].argmax(dim=-1)
            ids[:, position + 1] = next_token
    return [decode(row[1:].tolist(), vocab) for row in ids]


def unigram_precision(reference: str, predicted: str) -> float:
    expected = Counter(tokenize(reference))
    guessed = Counter(tokenize(predicted))
    if not guessed:
        return 0.0
    matches = sum(min(count, expected[word]) for word, count in guessed.items())
    precision = matches / sum(guessed.values())
    brevity = min(1.0, np.exp(1 - len(tokenize(reference)) / sum(guessed.values())))
    return float(precision * brevity)


def evaluate(
    model: Captioner, loader: DataLoader, vocab: list[str], limit_examples: int = 10,
) -> dict[str, Any]:
    model.eval()
    total = 0
    exact = 0
    bleu1 = 0.0
    token_hits = 0
    token_total = 0
    failures: list[dict[str, str]] = []
    with torch.inference_mode():
        for images, targets in loader:
            captions = predict(model, images, vocab)
            for generated, target in zip(captions, targets, strict=True):
                expected = decode(target[1:].tolist(), vocab)
                exact += int(generated == expected)
                bleu1 += unigram_precision(expected, generated)
                actual_tokens = tokenize(generated)
                expected_tokens = tokenize(expected)
                token_total += len(expected_tokens)
                token_hits += sum(
                    a == b for a, b in zip(actual_tokens, expected_tokens, strict=False)
                )
                if generated != expected and len(failures) < limit_examples:
                    failures.append({"reference": expected, "prediction": generated})
                total += 1
    if not total:
        raise ValueError("empty evaluation set")
    return {
        "samples": total,
        "exact_match": exact / total,
        "mean_sentence_bleu1": bleu1 / total,
        "position_token_accuracy": token_hits / max(1, token_total),
        "failures": failures,
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train_pairs = pairs_for_split(
        args.dataset, args.data_root, True, args.max_train, args.seed,
        args.train_annotations, args.train_images,
    )
    validation_pairs = pairs_for_split(
        args.dataset, args.data_root, False, args.max_test, args.seed + 1,
        args.test_annotations, args.test_images,
    )
    vocab = vocabulary([pair[1] for pair in train_pairs])
    training = DataLoader(
        CaptionPairs(train_pairs, vocab), batch_size=args.batch_size, shuffle=True,
    )
    validation = DataLoader(
        CaptionPairs(validation_pairs, vocab), batch_size=args.batch_size,
    )
    model = Captioner(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(args.epochs):
        model.train()
        costs = []
        for image, sequence in training:
            logits = model(image, sequence[:, :-1])
            loss = F.cross_entropy(
                logits.flatten(0, 1), sequence[:, 1:].reshape(-1), ignore_index=PAD,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            costs.append(float(loss.detach()))
        history.append({"epoch": epoch + 1, "loss": sum(costs) / len(costs)})
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "vocab": vocab, "dataset": args.dataset,
         "seed": args.seed}, args.output / "model.pt",
    )
    baseline_caption = sorted(
        Counter(pair[1] for pair in train_pairs).items(),
        key=lambda item: (-item[1], item[0]),
    )[0][0]
    baseline_exact = sum(
        pair[1].lower() == baseline_caption.lower() for pair in validation_pairs
    ) / len(validation_pairs)
    baseline_bleu1 = sum(
        unigram_precision(pair[1], baseline_caption) for pair in validation_pairs
    ) / len(validation_pairs)
    result = {
        "dataset": args.dataset, "train_samples": len(train_pairs),
        "test_samples": len(validation_pairs), "seed": args.seed,
        "epochs": args.epochs, "loss": history,
        "metrics": evaluate(model, validation, vocab),
        "constant_caption_baseline": {
            "caption": baseline_caption,
            "exact_match": baseline_exact,
            "mean_sentence_bleu1": baseline_bleu1,
        },
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def export(checkpoint: Path, directory: Path) -> None:
    import onnx
    import onnxruntime as ort

    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    vocab = data["vocab"]
    model = Captioner(len(vocab)).eval()
    model.load_state_dict(data["model"])
    image = torch.linspace(0, 1, 3 * SIDE * SIDE).reshape(1, 3, SIDE, SIDE)
    prefix = torch.tensor([[BOS] + [PAD] * (MAX_LEN - 1)])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "captioner.onnx"
    torch.onnx.export(
        model, (image, prefix), str(path), opset_version=17, dynamo=False,
        input_names=["image", "prefix"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "prefix": {0: "batch"},
                      "logits": {0: "batch"}},
    )
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": image.numpy(), "prefix": prefix.numpy()})[0]
    expected = model(image, prefix).detach().numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    manifest = {
        "schema_version": 1, "model_type": "cnn-gru-captioner",
        "dataset": data["dataset"], "image_shape": [1, 3, 32, 32],
        "prefix_shape": [1, MAX_LEN], "vocab": vocab,
        "pad": PAD, "bos": BOS, "eos": EOS, "max_len": MAX_LEN,
        "image_preprocessing": "RGB resize bilinear 32x32, NCHW float32 /255",
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Module 33 ONNX export/PyTorch parity: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    tr = actions.add_parser("train")
    tr.add_argument("--dataset", choices=("synthetic", "cifar10", "coco"), default="synthetic")
    tr.add_argument("--data-root", type=Path, default=Path("data/cifar10"))
    tr.add_argument("--train-annotations", type=Path)
    tr.add_argument("--test-annotations", type=Path)
    tr.add_argument("--train-images", type=Path)
    tr.add_argument("--test-images", type=Path)
    tr.add_argument("--max-train", type=int, default=100)
    tr.add_argument("--max-test", type=int, default=40)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--batch-size", type=int, default=20)
    tr.add_argument("--lr", type=float, default=0.001)
    tr.add_argument("--output", type=Path, default=Path("runs/module33"))
    ex = actions.add_parser("export")
    ex.add_argument("--checkpoint", type=Path, required=True)
    ex.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        if min(args.epochs, args.batch_size, args.max_train, args.max_test) < 1:
            parser.error("training counts must be positive")
        train(args)
    else:
        export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
