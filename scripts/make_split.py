"""Create data/splits/dev.txt and test.txt ONCE (seed 42, group-aware). Never re-run.

Copies of the same photo (found by data.duplicate_groups) are kept on the same side,
so the test set contains no image whose twin was used for tuning. The groups are saved
in data/splits/duplicate_groups.txt (one group per line, only groups of 2 or more).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import duplicate_groups, find_dataset, make_split  # noqa: E402
from src.evaluate import DATA, SPLITS  # noqa: E402

if __name__ == "__main__":
    if (SPLITS / "dev.txt").exists():
        raise SystemExit("Split already exists. It is fixed; do not change it.")
    img_dir = find_dataset(DATA)[0]
    groups = duplicate_groups(img_dir)
    SPLITS.mkdir(parents=True, exist_ok=True)
    (SPLITS / "duplicate_groups.txt").write_text(
        "\n".join(" ".join(g) for g in groups if len(g) > 1) + "\n")
    dev, test = make_split(img_dir, SPLITS, groups=groups)
    print(len(groups), "unique photos |", len(dev), "dev /", len(test), "test")
