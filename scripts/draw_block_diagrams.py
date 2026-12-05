"""Draw the block diagrams of the baselines and Pipelines A, B, C (spec 3.4, W12-T1).

Each arrow carries the data type and value range passed between the two stages.
Output: report/figures/block_<name>.png.  Usage: python -m scripts.draw_block_diagrams
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import ROOT  # noqa: E402

U8 = "uint8 0-255"
BIN = "uint8 {0, 255}"
LOAD = ("load_image\nRGBA->white, 16->8 bit\nresize to W = 400, gray",
        "PNG file\nuint8/16, 3-4 ch")
BOX = "(x1, y1, x2, y2)\nints at W, or None"
OUT = ("box / 'no plate'\n÷ scale -> original px", None)

DIAGRAMS = {
    "baselines": ("Baselines 1 and 2 (Week 10)", [
        LOAD,
        ("threshold\n1: gray > 127\n2: Otsu on gray", U8),
        ("2 only: opening\n3x3 square", BIN),
        ("largest connected\nobject (8-conn.)", BIN),
        OUT[0:1] + (BOX,),
    ]),
    "A": ("Pipeline A: gradient magnitude + threshold", [
        LOAD,
        ("Sobel magnitude\nsqrt(Gx² + Gy²)", U8),
        ("scale to uint8\n255 · |G| / max", "float64 >= 0\n(max 4·255·sqrt2)"),
        ("global threshold\nt = 100", U8),
        ("largest connected\nobject", BIN),
        OUT[0:1] + (BOX,),
    ]),
    "B": ("Pipeline B: A + smoothing + direction-specific mask + Otsu + edge linking", [
        LOAD,
        ("Gaussian smoothing\n5x5 (REFLECT_101)", U8),
        ("Sobel-x  |Gx|\n(vertical strokes)", U8),
        ("scale to uint8\n255 · |Gx| / max", "float64 >= 0\n(max 4·255)"),
        ("Otsu threshold\nper image", U8),
        ("edge linking: fill\nrow gaps <= 8 px", BIN),
        ("largest connected\nobject", BIN),
        OUT[0:1] + (BOX,),
    ]),
    "C": ("Pipeline C (reference): B's front end + morphological grouping + "
          "selection by area, shape and character transitions", [
              LOAD,
              ("Gaussian smoothing\n5x5", U8),
              ("Sobel-x |Gx|, scale by\n99.5th pct, clip 255", U8),
              ("Otsu t; 3 binaries\nt, 1.5t, 2t", U8 + "\n(edge map)"),
              ("closing 9x3, 17x3, 31x5\nthen opening 3x3\n= 9 masks", "3 x " + BIN),
              ("connected objects\nfilter: area 0.23-14.6 %\naspect 1.39-5, extent>=.45",
               "9 x " + BIN),
              ("score = char transitions\nx gray std in the box\nkeep the best",
               "candidate boxes\n+ gray uint8"),
              OUT[0:1] + (BOX,),
          ]),
}


def draw(name, title, stages):
    """Boxes left to right; the label above each arrow is the type of the data on it."""
    n = len(stages)
    fig, ax = plt.subplots(figsize=(2.55 * n, 2.7))
    ax.set_xlim(0, 2.55 * n)
    ax.set_ylim(0, 2.7)
    ax.axis("off")
    for i, (label, incoming) in enumerate(stages):
        x = 0.15 + 2.55 * i
        last = i == n - 1
        ax.add_patch(FancyBboxPatch((x, 0.55), 1.98, 1.15, boxstyle="round,pad=0.03",
                                    fc="#f2f5f8" if not last else "#e6f2e6",
                                    ec="#33475b", lw=1.2))
        ax.text(x + 0.99, 1.125, label, ha="center", va="center", fontsize=8)
        if i > 0:
            ax.annotate("", xy=(x - 0.02, 1.125), xytext=(x - 0.58, 1.125),
                        arrowprops=dict(arrowstyle="->", color="#33475b", lw=1.3))
        if incoming:
            ax.text(x - 0.3 if i > 0 else x + 0.99, 2.05 if i > 0 else 0.25,
                    incoming, ha="center", va="center", fontsize=7, color="#b03a2e")
    ax.set_title(title, fontsize=10, loc="left")
    out = ROOT / "report" / "figures" / f"block_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for key, (title, stages) in DIAGRAMS.items():
        print(draw(key, title, stages))
