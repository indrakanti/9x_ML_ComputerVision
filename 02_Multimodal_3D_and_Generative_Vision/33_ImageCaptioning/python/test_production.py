"""CPU-only educational captioner, COCO fixture, and evaluation tests."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from production import (
    BOS,
    MAX_LEN,
    Captioner,
    CaptionPairs,
    decode,
    encode,
    evaluate,
    pairs_for_split,
    predict,
    unigram_precision,
    vocabulary,
)
from torch.utils.data import DataLoader


def test_trainable_decoder() -> None:
    vocab = vocabulary(["a photo of a car", "a photo of a cat"])
    network = Captioner(len(vocab))
    image = torch.rand(2, 3, 32, 32)
    prefix = torch.ones(2, MAX_LEN, dtype=torch.long)
    scores = network(image, prefix)
    assert scores.shape == (2, MAX_LEN, len(vocab))
    scores.square().mean().backward()
    assert network.encoder[0].weight.grad is not None
    assert network.embedding.weight.grad is not None
    assert network.decoder.weight_ih_l0.grad is not None


def test_tokens() -> None:
    vocab = vocabulary(["a photo of a cat"])
    mapping = {word: i for i, word in enumerate(vocab)}
    ids = encode("a photo of a cat", mapping)
    assert ids[0] == BOS
    assert len(ids) == MAX_LEN
    assert decode(ids[1:], vocab) == "a photo of a cat"
    assert unigram_precision("a cat", "a cat") == pytest.approx(1.0)


def test_synthetic_evaluation() -> None:
    pairs = pairs_for_split("synthetic", Path("unused"), True, 10, 42)
    vocab = vocabulary([item[1] for item in pairs])
    loader = DataLoader(CaptionPairs(pairs, vocab), batch_size=5)
    model = Captioner(len(vocab))
    result = evaluate(model, loader, vocab)
    assert result["samples"] == 10
    assert 0 <= result["exact_match"] <= 1
    assert 0 <= result["mean_sentence_bleu1"] <= 1
    assert len(predict(model, next(iter(loader))[0], vocab)) == 5


def test_real_image_coco_annotations(tmp_path: Path) -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "example.png")
    data = {
        "images": [{"id": 3, "file_name": "example.png"}],
        "annotations": [{"id": 5, "image_id": 3, "caption": "a small black square"}],
    }
    path = tmp_path / "captions.json"
    path.write_text(json.dumps(data))
    pairs = pairs_for_split("coco", tmp_path, True, 1, 42, path, tmp_path)
    vocab = vocabulary([pairs[0][1]])
    pixels, tokens = CaptionPairs(pairs, vocab)[0]
    assert pixels.shape == (3, 32, 32)
    assert decode(tokens[1:].tolist(), vocab) == "a small black square"
