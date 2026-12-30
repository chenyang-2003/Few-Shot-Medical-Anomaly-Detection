# Modified for the BMAD release. See THIRD_PARTY.md for SubspaceAD attribution.
"""Single-run entry point for the main, independently resampled protocol."""
import hashlib
import random

import numpy as np
import torch

from PCA_mad.config import EV, LAYERS, RES, ROTATIONS, SEED, get_args
from PCA_mad.data.datasets import BMAD, rgb
from PCA_mad.utils.common import fresh_dir, save_json
from PCA_mad.utils.provenance import config_digest, file_digest, runtime
from tools.check_data import evaluation_scope


def training_stream(paths, extractor, history):
    from PCA_mad.data.transforms import get_augmentation_transform

    def feature_generator_full():
        # Draw all views before encoding, as in the original full-image branch.
        views, angles = [], []
        transform = get_augmentation_transform(angles)
        for path in paths:
            image = rgb(path)
            views.append(image)
            for _ in range(ROTATIONS):
                views.append(transform(image))
        history.append(angles)
        for image in views:
            yield extractor.extract_tokens(image)

    return feature_generator_full


def run(args):
    from PCA_mad.core.extractor import FeatureExtractor
    from PCA_mad.core.pca import PCAModel
    from PCA_mad.evaluation import evaluate
    from PCA_mad.post_process.scoring import calculate_anomaly_scores

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    data = BMAD(args.dataset_name, args.dataset_path, args.limit_per_class)
    inventory = data.inventory_digest()
    if args.expected_inventory and args.expected_inventory != inventory:
        raise ValueError("Dataset inventory changed since grid planning")
    split = evaluation_scope(data, args, checked=bool(args.expected_inventory))
    paths = data.references(args.k_shot)
    out = fresh_dir(args.outdir)
    extractor = FeatureExtractor(args.model_ckpt, args.model_cache, args.device)
    probe = extractor.extract_tokens(rgb(paths[0]))
    tokens, dim = probe.shape
    batches = len(paths) * (1 + ROTATIONS)
    history = []
    model = PCAModel(ev=EV)
    model.device = extractor.device
    params = model.fit(training_stream(paths, extractor, history), dim, batches * tokens, batches)
    config = dict(
        protocol="resampled_views",
        split=split,
        dataset=data.name,
        category=data.category,
        k=args.k_shot,
        seed=SEED,
        environment=runtime(args.model_ckpt, extractor.device),
        inventory_sha256=inventory,
        image_res=RES,
        layers=LAYERS,
        grid=extractor.side,
        feature_dim=dim,
        pca_ev=EV,
        tokens_per_pass=batches * tokens,
        rotations_per_reference=ROTATIONS,
        angles_by_pass=history,
        limit_per_class=args.limit_per_class,
    )
    save_json(out / "run_config.json", config)

    def predict(index, path):
        feats = extractor.extract_tokens(rgb(path))
        patch = calculate_anomaly_scores(feats, params)
        return patch.reshape(extractor.side, extractor.side)

    results = evaluate(data, predict, out, args.cache_dir, args.heatmaps)
    results.update(rank=params["k"], mean_sha256=hashlib.sha256(params["mu"].tobytes()).hexdigest())
    results.update(
        dataset=data.name, k=args.k_shot, seed=SEED, protocol=config["protocol"],
        split=split, config_sha256=config_digest(config),
        scores_sha256=file_digest(out / "image_scores.csv"),
    )
    save_json(out / "metrics.json", results)
    print(results)


if __name__ == "__main__":
    run(get_args())
