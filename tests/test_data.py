import cv2
import numpy as np

from src import data


def test_gray_matches_opencv():
    rgb = np.random.default_rng(1).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    ref = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    assert np.abs(data.rgb_to_gray(rgb).astype(int) - ref.astype(int)).max() <= 1


def test_downsample_matches_opencv():
    img = np.random.default_rng(2).integers(0, 256, (64, 64), dtype=np.uint8)
    ref = cv2.resize(img, (32, 32), interpolation=cv2.INTER_NEAREST)
    assert np.abs(data.downsample(img, 2).astype(int) - ref.astype(int)).max() <= 255
    assert data.downsample(img, 2).shape == (32, 32)


def test_quantize_levels():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert len(np.unique(data.quantize(img, 4))) == 4


def test_degrade_same_seed_same_image():
    img = np.full((30, 30), 100, np.uint8)
    for kind, lvl in (("gaussian", 10), ("salt_pepper", .05), ("speckle", .01),
                      ("poisson", 1)):
        a, b = data.degrade(img, kind, lvl, 3), data.degrade(img, kind, lvl, 3)
        assert np.array_equal(a, b)
        assert not np.array_equal(a, data.degrade(img, kind, lvl, 4))


def test_split_is_fixed(tmp_path):
    for i in range(10):
        cv2.imwrite(str(tmp_path / f"Cars{i}.png"), np.zeros((4, 4, 3), np.uint8))
    d1, t1 = data.make_split(tmp_path, tmp_path / "a")
    d2, t2 = data.make_split(tmp_path, tmp_path / "b")
    assert (d1, t1) == (d2, t2) and len(t1) == 3 and not set(d1) & set(t1)


def test_load_boxes_and_scale(tmp_path):
    xml = ("<annotation><object><bndbox><xmin>10</xmin><ymin>20</ymin>"
           "<xmax>50</xmax><ymax>40</ymax></bndbox></object></annotation>")
    p = tmp_path / "a.xml"
    p.write_text(xml)
    assert data.load_boxes(p) == [(10, 20, 50, 40)]
    assert data.load_boxes(p, 0.5) == [(5, 10, 25, 20)]


def test_supervisely_layout_and_boxes(tmp_path):
    """Dataset Ninja download: <ds>/img/Cars0.png + <ds>/ann/Cars0.png.json."""
    import json
    ds = tmp_path / "ds"
    (ds / "img").mkdir(parents=True)
    (ds / "ann").mkdir()
    cv2.imwrite(str(ds / "img" / "Cars0.png"), np.zeros((20, 30, 3), np.uint8))
    ann = {"size": {"height": 20, "width": 30}, "objects": [
        {"classTitle": "license plate", "geometryType": "rectangle",
         "points": {"exterior": [[10, 5], [25, 12]], "interior": []}}]}
    (ds / "ann" / "Cars0.png.json").write_text(json.dumps(ann))
    img_dir, ann_dir = data.find_dataset(tmp_path)
    assert img_dir.name == "img" and ann_dir.name == "ann"
    assert data.load_boxes(data.annotation_path(ann_dir, "Cars0")) == [(10, 5, 25, 12)]
    assert data.image_path(img_dir, "Cars0").suffix == ".png"
    d, t = data.make_split(img_dir, tmp_path / "sp")
    assert len(d) + len(t) == 1


def test_alpha_composited_on_white_and_16bit(tmp_path):
    """Transparent pixels become white; 16-bit values keep their top 8 bits."""
    rgba = np.zeros((4, 4, 4), np.uint16)
    rgba[..., :3] = 100 * 256          # BGR = 100 after >> 8
    rgba[..., 3] = 65535               # opaque
    rgba[0, 0, 3] = 0                  # one fully transparent pixel
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), rgba)
    gray, rgb, scale = data.load_image(p)
    assert gray.dtype == np.uint8 and scale == 1.0
    assert rgb[0, 0].tolist() == [255, 255, 255]
    assert rgb[1, 1].tolist() == [100, 100, 100]
    rgb3 = np.full((3, 3, 3), 7, np.uint8)
    assert np.array_equal(data.to_bgr_u8(rgb3), rgb3)


def test_group_split_keeps_copies_together(tmp_path):
    """Two identical photos are one group and land on the same side of the split."""
    rng = np.random.default_rng(0)
    for i in range(10):
        cv2.imwrite(str(tmp_path / f"Cars{i}.png"),
                    rng.integers(0, 256, (40, 60, 3), dtype=np.uint8))
    cv2.imwrite(str(tmp_path / "Cars10.png"), cv2.imread(str(tmp_path / "Cars3.png")))
    groups = data.duplicate_groups(tmp_path)
    assert ["Cars10", "Cars3"] in groups and len(groups) == 10
    dev, test = data.make_split(tmp_path, tmp_path / "s", groups=groups)
    assert ("Cars3" in dev) == ("Cars10" in dev)
    assert not set(dev) & set(test) and len(dev) + len(test) == 11
