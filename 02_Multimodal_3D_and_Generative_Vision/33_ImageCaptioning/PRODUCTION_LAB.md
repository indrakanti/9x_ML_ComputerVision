# Module 33 — Train → Evaluate → Export → Deploy

This production lab builds a **trainable CNN–GRU image captioner**. It is an intentionally compact captioning baseline that can be retrained on real image/caption pairs. It is not BLIP or a current best-performing caption generator; the separate pretrained BLIP example in [README](README.md) remains available.

## 1. Understand — architecture and math

```text
RGB 32x32 ── Conv/ReLU/Pool/Conv/GlobalPool/Linear ──> initial GRU state
caption [BOS, w1, w2, ...] ── token embedding ─────> GRU decoder ── linear ──> next-token logits
                                                          ↓
                                           teacher-forced cross entropy, PAD masked
```

For image `I`, vocabulary tokens `w_0,...,w_T`:

- `h_0 = tanh(W_f * CNN(I))`
- `h_t = GRU(Embedding(w_(t-1)), h_(t-1))`
- `P(w_t | I,w_<t) = softmax(W_out h_t)`
- `L = -(1/N) Σ_t log P(w_t | I,w_<t)`, excluding padding tokens.

During inference, start with `<bos>` and greedily select the next token until `<eos>` or max length 12. The ONNX export includes the **actual trainable CNN and recurrent decoder**. Native C++ runs this exported model autoregressively, rather than substituting a synthetic attention kernel.

## 2. Train

The script supports two distinct datasets:

| Dataset | Ground truth | Appropriate claims |
|---|---|---|
| `synthetic` | generated color-striped patterns and templated captions | train/export/deployment CI only |
| `cifar10` | **real CIFAR-10 images**, but **templated class-label captions** such as “a photo of a cat” | supervised label-to-sentence proxy, **not** human captioning quality |
| `coco` | real images with their **human-written COCO-style captions** | actual supervised image caption learning and image-caption evaluation |

Use distinct train and validation/test annotations and images for COCO. The annotations file must have `images` and `annotations` arrays with COCO-compatible `id`, `image_id`, `file_name`, and `caption` entries. Download officially permitted training/validation images and annotations separately; large assets remain untracked. The existing optional pretrained BLIP lab is another real-world inference baseline.

```bash
python 02_Multimodal_3D_and_Generative_Vision/33_ImageCaptioning/python/production.py train \
  --dataset synthetic --epochs 1 --max-train 40 --max-test 20 \
  --output runs/module33-smoke

# After obtaining a verified CIFAR-10 archive (same dataset as Module 32):
python 02_Multimodal_3D_and_Generative_Vision/33_ImageCaptioning/python/production.py train \
  --dataset cifar10 --data-root data/cifar10 --epochs 5 \
  --max-train 1500 --max-test 300 --seed 42 \
  --output runs/module33-cifar10

# Human-annotated COCO-style images/captions:
python 02_Multimodal_3D_and_Generative_Vision/33_ImageCaptioning/python/production.py train \
  --dataset coco \
  --train-images /datasets/coco/train2017 --train-annotations /datasets/coco/annotations/captions_train2017.json \
  --test-images /datasets/coco/val2017 --test-annotations /datasets/coco/annotations/captions_val2017.json \
  --max-train 5000 --max-test 500 --epochs 10 --output runs/module33-coco
```

The label-template task cannot establish robustness to novel objects or human-style language. For COCO, multiple human captions may exist per image; this baseline evaluates *individual reference pairs*. For published captioning comparisons, use multi-reference BLEU-4/CIDEr/SPICE from official evaluation tooling, not this educational metric.

## 3. Evaluate

`metrics.json` contains training loss, held-out **greedy exact match**, mean sentence BLEU-1 with a brevity penalty, position-aligned token accuracy, and up to ten reference/prediction failure examples. Metrics are computed on held-out image/caption pairs. These are appropriate smoke and learning signals, **not interchangeable with standard COCO corpus BLEU-4/CIDEr**.

A CI-triggered real-CIFAR run trains with a seeded subset and preserves its actual evaluation artifacts. Do not assert achieved scores until a passing workflow result exists.

## 4. Export

```bash
python 02_Multimodal_3D_and_Generative_Vision/33_ImageCaptioning/python/production.py export \
  --checkpoint runs/module33-cifar10/model.pt \
  --output runs/module33-cifar10/export
```

The exporter writes `captioner.onnx` (image [N,3,32,32] float32, `prefix` [N,12] int64, logits [N,12,V]), and `manifest.json` with schema version, **ordered vocabulary**, special tokens, preprocessing, maximum sequence length and SHA-256 model hash. It validates ONNX structure and checks PyTorch-vs-ONNX Runtime numerical parity on a deterministic fixture.

## 5. Deploy — real C++17 ONNX Runtime

The C++17 `cv9x_module33_onnx` binary consumes a PNG/JPEG, checks the manifest/model hash, decodes and preprocesses with OpenCV, then performs autoregressive greedy captioning through ONNX Runtime CPU:

```bash
cmake -S . -B build-native -G Ninja \
  -DCV9X_ONNXRUNTIME_ROOT=/absolute/path/to/onnxruntime-sdk
cmake --build build-native --parallel

build-native/02_Multimodal_3D_and_Generative_Vision/33_ImageCaptioning/cpp/cv9x_module33_onnx \
  --bundle runs/module33-cifar10/export --image /path/to/photo.png
```

Outputs a JSON caption, backend, and **measured native CPU p50/p95/mean image-to-text latency plus peak process RSS** over ten warm inferences after two warm-ups. Timing includes image decoding, preprocessing and autoregressive ONNX inference, but excludes session initialization. CPU CI uses the existing pinned ONNX Runtime 1.20.1 SDK plus OpenCV, OpenSSL and nlohmann-json. It tests **native/Python caption equality on a lossless 32×32 real PNG** and confirms modified model bytes are rejected.

**Known limits:** PIL and OpenCV image resizing are not guaranteed pixel-exact on arbitrary camera sizes; the test only establishes lossless 32×32 parity. This baseline is small and slow on larger vocabularies because it re-evaluates the decoder for each token rather than caching recurrent state. Jetson/TensorRT/other hardware targets have **not** been benchmarked or validated. There are no safety-qualified guarantees.

## 6. Reuse and acceptance

- Keep `captioner.onnx` **and its matching manifest** together; do not silently change ordered vocabulary, token IDs or normalization.
- Confirm real-data training/evaluation and inspect failure examples.
- Verify C++ outputs against Python on target-size images before integration.
- Measure warm-up, p50/p95 latency, peak memory, memory allocation and artifact sizes on the intended deployment platform; this simple CLI reports only one end-to-end inference sample.
- For full COCO-quality evaluation, extend the lab to multi-reference metrics, train-validation separation by image IDs, and multiple independent runs.
