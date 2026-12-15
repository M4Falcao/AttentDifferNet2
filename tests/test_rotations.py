"""Fixed test rotations of the image head made on the device."""

import glob
import os

import numpy as np
import torch
from PIL import Image

from core import data
from core.data import TestDataset
from core.evaluation import image_head_scores
from core.model import SEDifferNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, 'dummy_dataset')
IMAGE = sorted(glob.glob(os.path.join(DATASET, 'dummy_class', 'test', '*', '*.png')))[-1]


def test_device_rotations_match_the_dataset_rotations():
    image = Image.open(IMAGE).convert('RGB')
    reference = data._stack_views(image, 64, True, None)
    rotated = data.rotated_views(data.eval_transform()(image)[None], 64)
    assert rotated.shape == reference.shape
    differing = ((rotated - reference).abs().amax(dim=1) > 1e-5).float().mean()
    assert differing < 1e-4


def test_image_scores_barely_change():
    torch.manual_seed(0)
    model = SEDifferNet().eval()
    reference = image_head_scores(model, TestDataset(DATASET, 'dummy_class', n_views=64), 'cpu')
    scores = image_head_scores(model, TestDataset(DATASET, 'dummy_class'), 'cpu')
    assert np.allclose(scores, reference, rtol=1e-3)
