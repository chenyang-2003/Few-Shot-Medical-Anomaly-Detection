# Few-Shot Medical Anomaly Detection via Training-Free Normal Subspace Modeling

[Quick start](#quick-start) · [Data preparation](docs/datasets.md) · [Experiments](docs/experiments.md) · [Configurations](configs/) · [Credits](THIRD_PARTY.md)

This repository contains the experimental code for fitting a normal subspace from a small set of medical images. It adapts the [SubspaceAD](https://github.com/CLendering/SubspaceAD) pipeline to three [BMAD](https://github.com/DorisBao/BMAD) localization datasets. The experiments measure how the number of normal references, retained PCA rank and rotation augmentation affect image detection and pixel localization.

The encoder stays frozen. During fitting, two passes over normal patch descriptors estimate a mean and a PCA basis. At inference, each patch receives the squared distance to that subspace. Upsampling and smoothing produce a pixel map, and the highest-scoring 1% of pixels determine the image score.

```mermaid
flowchart LR
    R[Normal references] --> A[Original and rotations]
    A --> E[Frozen DINOv2]
    E --> P[Streaming PCA]
    Q[Test image] --> F[Frozen DINOv2]
    F --> S[Squared residual]
    P --> S
    S --> H[Pixel map]
    H --> I[Image score]
```

## Quick start

Run from the repository root with Python 3.10. The commands below use CUDA 11.8 on a compatible NVIDIA GPU. For CPU testing or another platform, replace the PyTorch installation line with the matching [PyTorch build](https://pytorch.org/get-started/previous-versions/). The synthetic tests need no GPU, medical images or model download.

### Linux (Bash)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

### Windows (PowerShell)

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m unittest discover -s tests -v
```

For the remaining examples on PowerShell, replace the initial `python` with `& $python` in the same session.

### Run a small experiment

To run real inference, [prepare the RESC localization split](docs/datasets.md) and place the [DINOv2 giant snapshot](https://huggingface.co/facebook/dinov2-with-registers-giant/tree/8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb) in `../weights/dinov2`. Omit `--model_ckpt` to download the pinned revision automatically.

```sh
python -m tools.check_data --data-root ../datasets --datasets RESC --strict
python main.py --dataset_name RESC --dataset_path ../datasets/RESC --model_ckpt ../weights/dinov2 --k_shot 1 --limit-per-class 2 --outdir ../runs/smoke
```

The smoke test selects one normal reference and evaluates two images per class. Open `../runs/smoke/metrics.json` to see the fitted rank, test counts, image AUROC, image AP, pixel AUROC and pixel AP. Remove `--limit-per-class` for a complete test split. Each invocation needs a new or empty output directory.

Expect `scope=smoke`, four test images, 1,048,576 evaluated pixels and 40,176 patch descriptors per fitting pass. The four ranking metrics should be finite fractions in [0, 1]. These numbers check the pipeline only. A standard run validates the complete benchmark split. Use `--custom-data` for intentionally different split sizes. See [resources and outputs](docs/experiments.md#outputs-and-resources) before a full run.

## Experiments

| Experiment | Entry point | Design |
| --- | --- | --- |
| Single fit | [main.py](main.py) | One dataset and reference budget |
| Reference scaling | [scripts/run_grid.py](scripts/run_grid.py) | Three datasets × eight nested budgets, 24 separate fits |
| Paired ablations | [ablations/](ablations/) | Centroid, capacity, stability, augmentation and rotation |
| Verification | [tools/](tools/) | Check data, validate runs and export a CSV summary |

Preview the full main grid without loading the encoder or creating results.

```sh
python -m scripts.run_grid --data-root ../datasets --outdir ../runs/main --dry-run
```

Start a paired one-shot augmentation comparison on a small test subset.

```sh
python -m ablations --study augmentation --dataset_name RESC --dataset_path ../datasets/RESC --model_ckpt ../weights/dinov2 --seeds 42 --ks 1 --limit-per-class 2 --cache-queries --outdir ../runs/paired
```

See the [experiment guide](docs/experiments.md) for all commands, the figure mapping, memory estimates, output fields and the distinction between resampled and fixed views.

## Repository layout

```text
main.py             Single-run entry point
PCA_mad/            Data, encoder, PCA, scoring and evaluation
configs/            Main settings and paired study schedules
ablations/          Fixed-view fits and paired statistics
scripts/            Batch launcher
tools/              Dataset checks and result collection
tests/              CPU tests with generated inputs
docs/               Data layout and experiment guide
third_party/        Upstream license texts
```

## Data, attribution and use

Keep data, weights, caches and generated outputs outside the repository. The repository distributes experimental source code only. Research use requires appropriate access to the underlying datasets. Clinical performance has not been established.

No separate license is granted for the original contributions. The bundled licenses cover their respective upstream code.

Please credit [SubspaceAD](https://arxiv.org/abs/2602.23013), [DINOv2](https://github.com/facebookresearch/dinov2), [BMAD](https://arxiv.org/abs/2306.11876) and the individual data providers when using their work. See [third-party notices](THIRD_PARTY.md) for code provenance and license scope.
