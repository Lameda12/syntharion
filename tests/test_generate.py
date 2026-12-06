import numpy as np

from syntharion import spec
from syntharion.generate import NEG_TYPES, _flux_for_snr, _stamp, generate_batch, generate_tile


def test_batch_deterministic_balanced_and_in_range():
    x, y, _ = generate_batch(64, 1, 3)
    x2, y2, _ = generate_batch(64, 1, 3)
    assert x.shape == (64, 64, 64, 3) and np.array_equal(x, x2) and np.array_equal(y, y2)
    assert y.sum() == 32 and x.min() >= spec.Z_MIN and x.max() <= spec.Z_MAX
    assert not np.array_equal(x, generate_batch(64, 1, 3, stream=1)[0])


def test_all_negative_types_run():
    rng = np.random.default_rng(0)
    for t in NEG_TYPES:
        img, m = generate_tile(rng, 0, neg_type=t)
        assert img.shape == (64, 64) and np.isfinite(img).all() and m["artefact"] == t


def test_snr_calibration():
    # matched-filter SNR over many noise draws should match the requested SNR
    K = _stamp(31.5, 31.5, 1.0, 5.0, 0.3)
    F = _flux_for_snr(K, 10.0, 1.0)
    rng = np.random.default_rng(0)
    est = [((F * K + rng.normal(0, 1, K.shape)) * K).sum() / np.sqrt((K**2).sum()) for _ in range(2000)]
    assert abs(np.mean(est) - 10) < 0.2 and abs(np.std(est) - 1) < 0.1


def test_model_rescaling_maps_z_range_to_0_255():
    layer = spec.build_model(None).get_layer("z_to_255")
    out = layer(np.array([[spec.Z_MIN, spec.Z_MAX]], np.float32)).numpy()
    assert np.allclose(out, [[0, 255]], atol=1e-3)
