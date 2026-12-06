"""Synthetic ZTF-like difference-image tiles. Units: ADU. Pure numpy, seeded, fast."""
from __future__ import annotations

import numpy as np

from syntharion import spec

T = spec.TILE
GAIN = 6.2  # e-/ADU, ZTF-like; used for Poisson noise on sources
NEG_TYPES = ("empty", "cosmic_ray", "hot_pixel", "dipole", "star_residual", "edge_bleed")
_R = np.arange(T, dtype=np.float32)


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _stamp(cx: float, cy: float, sigma: float, length: float = 0.0, theta: float = 0.0) -> np.ndarray:
    """Unit-flux Gaussian PSF, optionally smeared into a linear trail of `length` px."""
    n = 1 if length < 0.1 else int(np.ceil(2 * length)) + 1
    t = np.zeros(1) if n == 1 else np.linspace(-0.5, 0.5, n) * length
    xs, ys = cx + t * np.cos(theta), cy + t * np.sin(theta)
    gx = np.exp(-0.5 * ((_R[None] - xs[:, None]) / sigma) ** 2)
    gy = np.exp(-0.5 * ((_R[None] - ys[:, None]) / sigma) ** 2)
    # einsum, not matmul: numpy 2.1 + macOS Accelerate emits spurious FP warnings on float32 matmul
    return np.einsum("ny,nx->yx", gy, gx) / (n * 2 * np.pi * sigma**2)


def _flux_for_snr(K: np.ndarray, snr: float, sigma_bg: float) -> float:
    # optimal matched-filter SNR = F * sqrt(sum K^2) / sigma_bg
    return snr * sigma_bg / float(np.sqrt((K**2).sum()))


def _near(rng: np.random.Generator, p_centre: float, spread: float) -> np.ndarray:
    if rng.uniform() < p_centre:
        return spec.CENTER + rng.uniform(-spread, spread, 2)
    return rng.uniform(1, T - 2, 2)


def _cosmic(rng, sigma_bg) -> np.ndarray:
    S = np.zeros((T, T), np.float32)
    x, y = _near(rng, 0.5, 8)
    th = rng.uniform(0, 2 * np.pi)
    amp = _logu(rng, 10, 300) * sigma_bg
    for k in range(int(rng.integers(1, 4))):
        ix, iy = int(round(x + k * np.cos(th))), int(round(y + k * np.sin(th)))
        if 0 <= ix < T and 0 <= iy < T:
            S[iy, ix] = amp * rng.uniform(0.6, 1.0)
    return S


def _hot(rng, sigma_bg) -> np.ndarray:
    S = np.zeros((T, T), np.float32)
    for _ in range(int(rng.integers(1, 4))):
        x, y = _near(rng, 0.4, 8).round().astype(int)
        S[y, x] = _logu(rng, 5, 100) * sigma_bg
    return S


def _dipole(rng, sigma_bg, sig_px) -> np.ndarray:
    cx, cy = spec.CENTER + rng.uniform(-4, 4, 2)
    sep, ang = rng.uniform(0.5, 3.0), rng.uniform(0, 2 * np.pi)
    dx, dy = 0.5 * sep * np.cos(ang), 0.5 * sep * np.sin(ang)
    k1, k2 = _stamp(cx + dx, cy + dy, sig_px), _stamp(cx - dx, cy - dy, sig_px)
    return _flux_for_snr(k1, _logu(rng, 5, 100), sigma_bg) * (k1 - rng.uniform(0.7, 1.3) * k2)


def _star_residual(rng, sigma_bg, sig_px) -> np.ndarray:
    cx, cy = spec.CENTER + rng.uniform(-6, 6, 2)
    core = _stamp(cx, cy, sig_px)
    F = _flux_for_snr(core, _logu(rng, 100, 2000), sigma_bg)
    r = np.hypot(_R[None] - cx, _R[:, None] - cy)
    r0, w = rng.uniform(1.5, 3.0) * 2.355 * sig_px, 0.4 * 2.355 * sig_px
    ring = np.exp(-0.5 * ((r - r0) / w) ** 2)
    ring /= ring.sum()
    a = rng.uniform(0.05, 0.5) * rng.choice([-1, 1])
    return (F * a * (core - rng.uniform(0.5, 1.2) * ring)).astype(np.float32)


def _edge_bleed(rng, sigma_bg) -> tuple[np.ndarray, tuple[str, int, int] | None]:
    S = np.zeros((T, T), np.float32)
    u = rng.uniform()
    if u < 0.4:  # saturated-star bleed column
        x0, amp = rng.uniform(3, T - 3), _logu(rng, 3, 30) * sigma_bg
        col = np.exp(-0.5 * ((_R - x0) / rng.uniform(0.6, 1.3)) ** 2)
        prof = np.exp(-_R / rng.uniform(15, 80))
        prof = prof if rng.uniform() < 0.5 else prof[::-1]
        S += amp * prof[:, None] * col[None]
    elif u < 0.8:  # edge band, +/- with exponential fall-off
        w, amp = rng.uniform(2, 10), _logu(rng, 2, 20) * sigma_bg * rng.choice([-1, 1])
        band = amp * np.exp(-_R / w)
        S += np.stack([band[:, None] * np.ones(T), band[::-1, None] * np.ones(T),
                       np.ones((T, 1)) * band[None], np.ones((T, 1)) * band[::-1][None]])[int(rng.integers(4))]
        return S, None
    else:  # zero-filled (masked) border
        return S, ("mask", int(rng.integers(4)), int(rng.integers(4, 17)))
    return S, None


def generate_tile(
    rng: np.random.Generator,
    label: int,
    neg_type: str | None = None,
    snr: float | None = None,
    rate: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Raw (64,64) float32 difference tile + parameter dict. Overrides are for previews/tests."""
    sigma_bg = _logu(rng, 3, 30)
    fwhm = rng.uniform(1.5, 3.5)  # arcsec
    sig_px = fwhm / spec.PIXEL_SCALE_ARCSEC / 2.3548
    meta = dict(label=int(label), artefact="asteroid" if label else "", extra="none", snr=np.nan,
                rate=np.nan, trail_px=np.nan, fwhm=fwhm, sigma_bg=sigma_bg)
    mask = None
    if label:
        snr = snr if snr is not None else _logu(rng, 3, 50)
        rate = rate if rate is not None else _logu(rng, 0.1, 30)  # arcsec/min
        length = rate * spec.EXPOSURE_S / 60 / spec.PIXEL_SCALE_ARCSEC
        r, a = 3 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        K = _stamp(spec.CENTER + r * np.cos(a), spec.CENTER + r * np.sin(a), sig_px, length, rng.uniform(0, np.pi))
        S = _flux_for_snr(K, snr, sigma_bg) * K
        meta.update(snr=snr, rate=rate, trail_px=length)
        if rng.uniform() < 0.3:  # clutter on positives so "clean" isn't a shortcut
            meta["extra"] = str(rng.choice(["cosmic_ray", "hot_pixel"]))
            S = S + (_cosmic if meta["extra"] == "cosmic_ray" else _hot)(rng, sigma_bg)
    else:
        neg_type = neg_type or str(rng.choice(NEG_TYPES))
        meta["artefact"] = neg_type
        S = np.zeros((T, T), np.float32)
        if neg_type == "cosmic_ray":
            S = _cosmic(rng, sigma_bg)
        elif neg_type == "hot_pixel":
            S = _hot(rng, sigma_bg)
        elif neg_type == "dipole":
            S = _dipole(rng, sigma_bg, sig_px)
        elif neg_type == "star_residual":
            S = _star_residual(rng, sigma_bg, sig_px)
        elif neg_type == "edge_bleed":
            S, mask = _edge_bleed(rng, sigma_bg)
    # Poisson noise on sources (sign-preserving, so dipoles/residuals get shot noise too)
    S = np.sign(S) * rng.poisson(np.abs(S) * GAIN) / GAIN
    img = S + rng.normal(rng.normal(0, 0.1 * sigma_bg), sigma_bg, (T, T))
    if mask:
        _, side, w = mask
        sl = [np.s_[:w, :], np.s_[-w:, :], np.s_[:, :w], np.s_[:, -w:]][side]
        img[sl] = 0.0
    return img.astype(np.float32), meta


def generate_batch(batch: int, seed: int, index: int, stream: int = 0):
    """Balanced batch -> (x (B,64,64,3), y (B,), meta dict of arrays). Pure function of (seed, stream, index).
    stream 0 = train, 1 = val: disjoint RNG streams."""
    rng = np.random.default_rng([seed, stream, index])
    y = (np.arange(batch) < batch // 2).astype(np.float32)
    rng.shuffle(y)
    tiles, metas = zip(*(generate_tile(rng, int(l)) for l in y))
    meta = {k: np.array([m[k] for m in metas]) for k in metas[0]}
    return spec.normalize(np.stack(tiles)), y, meta


def make_dataset(batch: int, steps: int, seed: int, stream: int = 0):
    """tf.data pipeline generating batches on the fly."""
    import tensorflow as tf

    def fn(i):
        x, y = tf.numpy_function(
            lambda j: generate_batch(batch, seed, int(j), stream)[:2], [i], [tf.float32, tf.float32])
        x.set_shape((batch, T, T, spec.CHANNELS))
        y.set_shape((batch,))
        return x, y

    return tf.data.Dataset.range(steps).map(fn, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
