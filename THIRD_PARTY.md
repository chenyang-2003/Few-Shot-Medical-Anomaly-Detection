# Third-party code, models and data

## Source code

The release adapts the local PCA-based pipeline for the BMAD experiments. The underlying extractor, PCA, scoring, augmentation and utility implementations correspond to [SubspaceAD](https://github.com/CLendering/SubspaceAD) by Camile Lendering, Erkut Akdag and Egor Bondarev. See their [paper and project](https://clendering.github.io/SubspaceAD/) and the included [Apache License 2.0](third_party/SubspaceAD-LICENSE.txt).

The adapted files use the local `PCA_mad` namespace. Changes include selecting the full-image mean-fusion and reconstruction paths, exposing model and device locations, implementing BMAD split and mask checks, recording rotations, restricting evaluation to four ranking metrics and separating paired experiments. The two-pass implementation in `PCA_mad/core/pca.py` credits [PCAonGPU](https://github.com/dnhkng/PCAonGPU). Its [MIT license and copyright notices](third_party/PCAonGPU-LICENSE.txt) are included.

The notices were checked against [SubspaceAD at ef56d5c](https://github.com/CLendering/SubspaceAD/tree/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7) and [PCAonGPU at 00d464e](https://github.com/dnhkng/PCAonGPU/tree/00d464e6b058b2d31c99c374d8bd500a14d7cf26). These are reference versions for the notice review. The original checkout revisions are unknown.

The license files in `third_party/` apply to their respective upstream projects. No separate license has been granted for the original contributions in this repository.

## External resources

- Meta's [DINOv2 with registers](https://huggingface.co/facebook/dinov2-with-registers-giant) model card identifies the weights as Apache 2.0. Obtain the model and processor separately. See also the [DINOv2 project](https://github.com/facebookresearch/dinov2).
- [BMAD](https://github.com/DorisBao/BMAD) provides the benchmark splits and describes its CC BY-NC-SA terms. Cite the [BMAD paper](https://arxiv.org/abs/2306.11876) and follow the original providers' access and usage terms. Links for each source are in the [data guide](docs/datasets.md).
- Python dependencies are installed separately using `requirements.txt` and retain their own licenses. The archive contains source, documentation, tests and notices only.
