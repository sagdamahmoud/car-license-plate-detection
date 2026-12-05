import numpy as np
import pytest

from src.evaluate import ROOT, load_config
from src.metrics import box_iou
from src.pipeline import run_config

NAMES = ["baseline_trivial", "baseline_simple", "pipeline_a", "pipeline_b",
         "pipeline_c", "final"]


@pytest.mark.parametrize("name", NAMES)
def test_every_config_runs(scene, name):
    img, _ = scene
    box, st = run_config(img, load_config(ROOT / "configs" / f"{name}.yaml"), True)
    assert box is None or len(box) == 4
    assert st["gray"].dtype == np.uint8


def test_pipeline_c_finds_synthetic_plate(scene):
    img, gt = scene
    box = run_config(img, load_config(ROOT / "configs" / "pipeline_c.yaml"))
    assert box is not None and box_iou(box, gt) > 0.5


def test_pipeline_c_beats_trivial_baseline(scene):
    img, gt = scene
    img = img.copy()
    img[:150, :] = 200  # bright sky: a fixed threshold of 127 now picks the sky
    c = run_config(img, load_config(ROOT / "configs" / "pipeline_c.yaml"))
    t = run_config(img, load_config(ROOT / "configs" / "baseline_trivial.yaml"))
    assert box_iou(c, gt) > (box_iou(t, gt) if t else 0)


def test_blank_image_gives_no_plate():
    box = run_config(np.full((200, 300), 120, np.uint8),
                     load_config(ROOT / "configs" / "pipeline_c.yaml"))
    assert box is None


def test_study_options_run(scene):
    """Every option used in the studies and ablations runs on a synthetic scene."""
    img, _ = scene
    base = load_config(ROOT / "configs" / "pipeline_c.yaml")
    for change in ({"enhance": "equalize"}, {"smooth": "median"},
                   {"smooth": "frequency"}, {"edge": "log"}, {"edge": "prewitt"},
                   {"threshold": "adaptive"}, {"order": "open_close"},
                   {"se_shape": "ellipse"}, {"edge": "roberts"},
                   {"enhance": "laplacian_sharpen"}, {"enhance": "gradient_sharpen"},
                   {"prefilter": "median"}, {"remove_lines": 0.4}, {"link_gap": 8},
                   {"score": "trans_contrast_eta"}, {"extent_filled": True}):
        run_config(img, {**base, **change})


def test_stage_types_match_block_diagram(scene):
    """uint8 0-255 images, uint8 {0, 255} masks, a box of 4 ints (report/figures)."""
    img, gt = scene
    box, st = run_config(img, load_config(ROOT / "configs" / "pipeline_c.yaml"), True)
    for k in ("gray", "enhanced", "smooth", "edges"):
        assert st[k].dtype == np.uint8 and st[k].shape == img.shape
    for k in ("binary", "opened"):
        assert st[k].dtype == np.uint8 and set(np.unique(st[k])) <= {0, 255}
    assert all(isinstance(v, int) for v in box) and box in st["candidates"]
    assert box_iou(box, gt) > 0.5


def test_final_config_is_frozen_and_equals_reference_c():
    """W13-T2: final.yaml is frozen and runs exactly like the reference Pipeline C."""
    final = load_config(ROOT / "configs" / "final.yaml")
    ref = load_config(ROOT / "configs" / "pipeline_c.yaml")
    assert final["frozen"] is True
    assert all(final[k] == v for k, v in ref.items())
