"""AttentDifferNet2 (image head + pixel head) under the comparison protocol.

    python -m experiments.run_adn2 --classes vari-grip --option plain
    python -m experiments.run_adn2 --classes vari-grip --option c19 \
        --image_head_from results/adn2-plain/runs --variants plain flips reflect+flips

Training runs ``train.py`` with the recipe ``adn2_<option>`` on the ``val`` copy of the
dataset, so the epochs of both heads are selected on the validation images only. The pixel-head
options share one image head: ``--image_head_from`` reuses the newest ``<class>/image_head.pt``
under that folder of earlier runs and trains only the pixel head.

Each inference variant (padding and TTA, see ``experiments/common.py``) is exported as
``adn2-<option>`` (``plain``) or ``adn2-<option>+<variant>``, with the map as the plain sum of
the levels and the NLL of each level (``experiments/levels.py``), so that ``postprocess_maps.py``
and ``select_config.py`` choose levels, aggregation, upsampling, sigma and image score with the
same code as for the baselines. The image score is always the image head's.
"""

import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

import config as c
from core import data
from core.data import TestDataset
from core.evaluation import image_views
from core.inference import AnomalyDetector
from core.model import image_anomaly_score
from core.pixel_head import LEVEL_CHANNELS, SCORE_MODES, compute_level_stats, levels_to_str
from core.utils import IMAGE_HEAD_FILE, PIXEL_HEAD_FILE, latest_run, resolve_device, resolve_models, set_seed
from experiments.common import (ROOT, SUBSETS, VARIANTS, output_dir, relative_image, save_outputs,
                                split_variant, subset_dataset)
from experiments.levels import save_levels

PAD = 112


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--option', default='plain', choices=sorted(c.ADN2_TRAINING_OPTIONS),
                        help='pixel-head training option (recipe adn2_<option>)')
    parser.add_argument('--dataset_name', default='insplad-seg')
    parser.add_argument('--splits_root', default='data_splits')
    parser.add_argument('--results', default='results')
    parser.add_argument('--image_head_from', default=None,
                        help='folder of earlier runs whose image heads are reused')
    parser.add_argument('--variants', nargs='+', default=['plain'], choices=VARIANTS)
    parser.add_argument('--image_epochs', nargs=2, type=int, default=None,
                        help='override the image-head epochs (pre, meta) of train.py')
    parser.add_argument('--pixel_epochs', type=int, default=None,
                        help='override the pixel-head epochs of the recipe')
    parser.add_argument('--device', default=c.device)
    args = parser.parse_args()
    args.name = f'adn2-{args.option}'
    return args


def train(args, val_dataset, classes, image_head=None):
    runs_dir = os.path.abspath(os.path.join(args.results, args.name, 'runs', '+'.join(classes)))
    command = [sys.executable, 'train.py', '--dataset', os.path.abspath(val_dataset),
               '--classes', *classes, '--recipe', f'adn2_{args.option}', '--output_dir', runs_dir,
               '--device', args.device]
    if image_head:
        command += ['--image_head', os.path.abspath(image_head)]
    if args.image_epochs:
        command += ['--image_epochs', *map(str, args.image_epochs)]
    if args.pixel_epochs:
        command += ['--pixel_epochs', str(args.pixel_epochs)]
    subprocess.run(command, cwd=ROOT, check=True)
    return latest_run(runs_dir)


def newest_image_head(root, class_name):
    if not root:
        return None
    found = glob.glob(os.path.join(root, '**', class_name, IMAGE_HEAD_FILE), recursive=True)
    return max(found, key=os.path.getmtime) if found else None


def class_models(args, val_dataset):
    """``{class: (image_head, pixel_head)}``; a class without a reusable image head trains both."""
    models = {}
    untrained = []
    for class_name in args.classes:
        image_head = newest_image_head(args.image_head_from, class_name)
        if image_head:
            run = train(args, val_dataset, [class_name], image_head)
            models[class_name] = (image_head, os.path.join(run, class_name, PIXEL_HEAD_FILE))
        else:
            untrained.append(class_name)
    if untrained:
        run = train(args, val_dataset, untrained)
        models.update({k: resolve_models(k, run) for k in untrained})
    return models


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def run_model(detector, views, image=True, pixel=True):
    score = (image_anomaly_score(detector.image_model, image_views(views, detector.device))
             if image else None)
    nll = detector.pixel_head.nll(data.first_view(views, detector.device))[0].numpy() if pixel else None
    return score, nll


def timed_pass(detector, dataset, image=True, pixel=True):
    """Image-head scores and per-level NLL of the images of ``dataset``, and the seconds per image
    spent in the model, timed as the baselines: the images are loaded and resized outside the
    clock, the first one warms the device up, and the clock waits for the device."""
    scores, nll, seconds = [], [], 0.0
    with torch.no_grad():
        for i, (views, _) in enumerate(tqdm(data.loader(dataset), leave=False)):
            views = views.to(detector.device)
            if i == 0:
                run_model(detector, views, image, pixel)
            synchronize(detector.device)
            start = time.perf_counter()
            score, levels = run_model(detector, views, image, pixel)
            synchronize(detector.device)
            seconds += time.perf_counter() - start
            scores.append(score)
            nll.append(levels)
    return scores, nll, seconds / len(dataset)


def subset_images(root, class_name):
    dataset = TestDataset(root, class_name)
    class_dir = os.path.join(root, class_name)
    return dataset, [relative_image(path, class_dir) for path, _, _ in dataset.samples]


def export(detector, root, out_dir, class_name, scores, image_seconds, info):
    """Pixel head of ``detector`` on one subset, saved with the image-head ``scores``."""
    dataset, images = subset_images(root, class_name)
    _, nll, seconds = timed_pass(detector, dataset, image=False)
    nll = np.stack(nll)
    start = time.perf_counter()
    maps = list(detector.maps(nll))
    seconds += image_seconds + (time.perf_counter() - start) / len(images)
    save_outputs(out_dir, images, dataset.labels, scores, maps, seconds)
    save_levels(out_dir, [list(levels) for levels in nll], info)


def variant_detector(models, variant, device):
    """Detector whose map is the plain sum of the levels, without smoothing, for ``variant``."""
    pad_mode, tta = split_variant(variant)
    recipe = dict(c.PIXEL_INFERENCE_DEFAULTS, pad=PAD if pad_mode else 0,
                  pad_mode=pad_mode or 'reflect', tta=tta, score_mode='raw', sigma=0.0)
    detector = AnomalyDetector(*models, device, recipe_override=recipe)
    detector.recipe['levels'] = levels_to_str(detector.pixel_head.trained_levels)
    return detector


def export_class(args, models, class_name, roots, device):
    base = AnomalyDetector(*models, device)
    scores = {}
    for subset in SUBSETS:
        image_scores, _, seconds = timed_pass(base, subset_images(roots[subset], class_name)[0],
                                              pixel=False)
        scores[subset] = image_scores, seconds
    stats_set = data.TrainDataset(roots['val'], class_name, n_views=1, transform=data.eval_transform())
    level_stats = {}
    for variant in args.variants:
        detector = variant_detector(models, variant, device)
        head = detector.pixel_head
        padding = detector.recipe['pad_mode'] if detector.recipe['pad'] else 'none'
        if padding not in level_stats:
            level_stats[padding] = compute_level_stats(head, data.loader(stats_set))
        info = dict(modes=list(SCORE_MODES), mean=[m for m, _ in level_stats[padding]],
                    std=[s for _, s in level_stats[padding]],
                    channels=[LEVEL_CHANNELS[level] for level in head.trained_levels])
        name = args.name if variant == 'plain' else f'{args.name}+{variant}'
        for subset in SUBSETS:
            export(detector, roots[subset], output_dir(args.results, name, class_name, subset),
                   class_name, *scores[subset], info)
        print(f"{class_name}: exported {name}")


def main():
    args = parse_args()
    set_seed(c.seed)
    device = resolve_device(args.device)
    roots = {subset: subset_dataset(args.splits_root, subset, args.dataset_name)
             for subset in SUBSETS}
    for class_name, models in class_models(args, roots['val']).items():
        export_class(args, models, class_name, roots, device)


if __name__ == '__main__':
    main()
