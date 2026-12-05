"""Gradio demo (W13-T6): upload a car photo and see every stage, the candidates, the
decision and the time of each stage. Built on the single entry point run_pipeline.

Run:   python -m app.app            (local, http://127.0.0.1:7860)
Colab: python -m app.app --share    (public link)
"""
import argparse
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.run_pipeline import run_pipeline  # noqa: E402

STAGES = [("gray", "1 gray (loader, W = 400)"), ("smooth", "2 Gaussian 5x5"),
          ("edges", "3 |Sobel-x|, scaled"), ("binary", "4 Otsu threshold (t)"),
          ("opened", "5 closings + opening (union of 9 masks)"),
          ("candidates_img", "6 candidates after area / shape rules"),
          ("outline", "7 boundary of the chosen object")]
CONFIG = str(ROOT / "configs" / "final.yaml")
EXAMPLES = [str(ROOT / "data" / "raw" / "ds" / "img" / f"{n}.png")
            for n in ("Cars381", "Cars307", "Cars106")]  # test: success, failure, collage


def demo(path):
    """Run the frozen final pipeline on one uploaded image."""
    if path is None:
        return None, [], {}, ""
    out, decision, st = run_pipeline(path, CONFIG)
    gallery = [(st[k], label) for k, label in STAGES if k in st]
    rows = "\n".join(f"| {k} | {v:.2f} |" for k, v in decision["stage_ms"].items())
    timing = (f"**Total: {decision['time_ms']:.1f} ms**\n\n| stage | ms |\n|---|---|\n"
              + rows)
    return out, gallery, decision, timing


def build():
    with gr.Blocks(title="License plate localization") as ui:
        gr.Markdown("## License plate localization with classical image processing\n"
                    "CSE281 · Pipeline C (frozen `configs/final.yaml`): Gaussian 5×5 → "
                    "Sobel-x → Otsu at 3 levels → closings 9/17/31 → area / shape rules "
                    "→ character-transition × contrast score. Green = plate box, "
                    "red = plate outline (A − erosion of A).")
        with gr.Row():
            inp = gr.Image(type="filepath", label="Car photo")
            out = gr.Image(label="Detected plate")
        btn = gr.Button("Run pipeline", variant="primary")
        gallery = gr.Gallery(label="Every stage", columns=4, height="auto")
        with gr.Row():
            dec = gr.JSON(label="Decision (box in original pixels)")
            tim = gr.Markdown()
        gr.Examples([e for e in EXAMPLES if Path(e).exists()], inputs=inp)
        btn.click(demo, inputs=inp, outputs=[out, gallery, dec, tim])
        inp.upload(demo, inputs=inp, outputs=[out, gallery, dec, tim])
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().launch(share=a.share, server_port=a.port)
