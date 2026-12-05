"""End-to-end test of data loading + evaluation on a tiny synthetic dataset."""
import cv2

from src.evaluate import (ROOT, diagnose_failure, evaluate, failure_type, load_config,
                          output_table, summarize, worst_table)
from tests.conftest import make_scene


def test_evaluate_on_fake_dataset(tmp_path):
    imgs, anns, splits = tmp_path / "images", tmp_path / "annotations", tmp_path / "s"
    for d in (imgs, anns, splits):
        d.mkdir()
    names = []
    for i in range(3):
        g, (x1, y1, x2, y2) = make_scene(seed=i)
        cv2.imwrite(str(imgs / f"Cars{i}.png"), cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        (anns / f"Cars{i}.xml").write_text(
            f"<annotation><object><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object></annotation>")
        names.append(f"Cars{i}")
    (splits / "dev.txt").write_text("\n".join(names))
    cfg = load_config(ROOT / "configs" / "pipeline_c.yaml")
    rows = evaluate(cfg, "dev", data_root=tmp_path, split_dir=splits)
    s = summarize(rows)
    assert s["n"] == 3 and s["det_rate"] == 1.0
    assert len(worst_table(rows, 2)) == 2
    table = output_table(rows)
    assert len(table) == 3 and all(t["decision"] == "plate found" for t in table)
    assert all(t["n_candidates"] >= 1 and t["box_area_px"] > 0 for t in table)


def test_failure_type_categories():
    g = [(100, 100, 200, 140)]  # 100 x 40 plate
    assert failure_type(dict(iou=0.9, pred=(100, 100, 200, 140), gt=g)) == "ok"
    assert failure_type(dict(iou=0.0, pred=None, gt=g)) == "no_prediction"
    assert failure_type(dict(iou=0.1, pred=(0, 0, 400, 300), gt=g)) == "too_large"
    assert failure_type(dict(iou=0.0, pred=(300, 0, 350, 20), gt=g)) == "elsewhere"
    assert failure_type(dict(iou=0.2, pred=(150, 100, 250, 140), gt=g)) == "off_target"


def test_diagnose_failure_on_synthetic_scene():
    img, gt = make_scene(seed=0)
    d, st = diagnose_failure(img, [gt], load_config(ROOT / "configs" / "final.yaml"))
    assert d["stage_category"] in ("selection_error", "rejected_by_rules", "no_edges",
                                   "merged", "fragmented")
    assert d["best_candidate_iou"] >= 0.5 and "candidates" in st
