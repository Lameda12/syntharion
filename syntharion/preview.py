"""6x6 grid of synthetic tiles (model-input view): 12 positives (SNR x rate) + 24 negatives (4 per type)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from syntharion import spec
from syntharion.generate import NEG_TYPES, generate_tile


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("preview.png"))
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    items = [generate_tile(rng, 1, snr=s, rate=r) for s in (5, 10, 25, 50) for r in (0.3, 3, 20)]
    items += [generate_tile(rng, 0, neg_type=t) for t in NEG_TYPES for _ in range(4)]
    fig, axes = plt.subplots(6, 6, figsize=(13, 14))
    for ax, (img, m) in zip(axes.flat, items):
        ax.imshow(spec.normalize(img)[..., 0], cmap="gray", vmin=-3, vmax=10, origin="lower")
        ax.set_xticks([]), ax.set_yticks([])
        if m["label"]:
            ax.set_title(f"POS snr={m['snr']:.0f} rate={m['rate']:.1f}\"/min\nfwhm={m['fwhm']:.1f}\" +{m['extra']}", fontsize=8, color="tab:green")
        else:
            ax.set_title(f"NEG {m['artefact']}\nfwhm={m['fwhm']:.1f}\"", fontsize=8, color="tab:red")
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
