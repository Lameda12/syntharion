"""Single source of truth for Syntharion's input spec. Train and validate both import this."""
from __future__ import annotations

import numpy as np

TILE = 64
CHANNELS = 3
CENTER = (TILE - 1) / 2  # tile centre in 0-indexed pixel coords (between pixels 31 and 32)
PIXEL_SCALE_ARCSEC = 1.01
EXPOSURE_S = 30.0
SIGMA_CLIP = 3.0
CLIP_ITERS = 5
Z_MIN, Z_MAX = -5.0, 10.0
# z in [Z_MIN, Z_MAX] -> [0, 255]: the EfficientNet base expects 0-255 pixels and rescales internally
RESCALE_SCALE = 255.0 / (Z_MAX - Z_MIN)
RESCALE_OFFSET = -Z_MIN * RESCALE_SCALE
DROPOUT = 0.3

SPEC = {
    "tile": TILE,
    "channels": CHANNELS,
    "normalisation": f"per-tile sigma-clipped z-score ({SIGMA_CLIP} sigma, {CLIP_ITERS} iters, MAD init), "
    f"clipped to [{Z_MIN}, {Z_MAX}], copied to {CHANNELS} channels",
    "pixel_scale_arcsec": PIXEL_SCALE_ARCSEC,
    "exposure_s": EXPOSURE_S,
    "model": "Rescaling(255/15, 255*5/15) + EfficientNetB1(imagenet, no top, 64x64x3) + GAP + Dropout(0.3) + Dense(1, sigmoid)",
}


def normalize(tiles: np.ndarray) -> np.ndarray:
    """(N,64,64) or (64,64) raw difference tiles -> (N,64,64,3) float32 model input."""
    x = np.asarray(tiles, dtype=np.float32)
    single = x.ndim == 2
    if single:
        x = x[None]
    if x.shape[1:] != (TILE, TILE):
        raise ValueError(f"expected (*, {TILE}, {TILE}), got {x.shape}")
    flat = x.reshape(len(x), -1).astype(np.float64)
    mu = np.median(flat, axis=1, keepdims=True)
    sd = np.maximum(1.4826 * np.median(np.abs(flat - mu), axis=1, keepdims=True), 1e-6)
    for _ in range(CLIP_ITERS):
        m = np.abs(flat - mu) < SIGMA_CLIP * sd
        n = m.sum(axis=1, keepdims=True)
        new_mu = (flat * m).sum(axis=1, keepdims=True) / np.maximum(n, 1)
        new_sd = np.sqrt((((flat - new_mu) ** 2) * m).sum(axis=1, keepdims=True) / np.maximum(n, 1))
        ok = (n >= 10) & (new_sd > 1e-6)  # keep old stats if the clip mask collapses
        mu, sd = np.where(ok, new_mu, mu), np.where(ok, new_sd, sd)
    z = np.clip((flat - mu) / sd, Z_MIN, Z_MAX).astype(np.float32).reshape(len(x), TILE, TILE)
    out = np.repeat(z[..., None], CHANNELS, axis=-1)
    return out[0] if single else out


def build_model(weights: str | None = "imagenet"):
    import keras
    from keras import layers

    base = keras.applications.EfficientNetB1(
        weights=weights, include_top=False, input_shape=(TILE, TILE, CHANNELS)
    )
    inp = keras.Input((TILE, TILE, CHANNELS))
    x = layers.Rescaling(RESCALE_SCALE, RESCALE_OFFSET, name="z_to_255")(inp)
    x = layers.GlobalAveragePooling2D()(base(x))
    x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="syntharion")
