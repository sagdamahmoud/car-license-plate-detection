import numpy as np
import pytest

from src.evaluate import ROOT, load_config
from src.pipeline import run_config

NAMES = ["baseline_trivial", "baseline_simple"]


@pytest.mark.parametrize("name", NAMES)
def test_every_config_runs(scene, name):
    img, _ = scene
    box, st = run_config(img, load_config(ROOT / "configs" / f"{name}.yaml"), True)
    assert box is None or len(box) == 4
    assert st["gray"].dtype == np.uint8
