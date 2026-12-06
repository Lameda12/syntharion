"""Train Syntharion on on-the-fly synthetic tiles only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from syntharion import spec
from syntharion.generate import make_dataset


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("models/syntharion.keras"))
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--per-epoch", type=int, default=200_000)
    p.add_argument("--val-size", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    a = p.parse_args()

    import keras

    keras.utils.set_random_seed(a.seed)
    steps, val_steps = a.per_epoch // a.batch, a.val_size // a.batch
    # train: stream 0, fresh batch indices every step; val: stream 1, fixed seed -> identical every epoch
    train = make_dataset(a.batch, steps * a.epochs, a.seed, stream=0)
    val = make_dataset(a.batch, val_steps, a.seed, stream=1)

    model = spec.build_model("imagenet")
    lr = keras.optimizers.schedules.CosineDecay(a.lr, steps * a.epochs)
    model.compile(
        optimizer=keras.optimizers.AdamW(lr, weight_decay=a.weight_decay),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc"), keras.metrics.AUC(name="roc_auc"),
                 keras.metrics.BinaryAccuracy(name="acc")],
    )
    class LossLog(keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            if batch == 0 and not hasattr(self, "seen"):
                self.seen = True
                print(f"\nloss at start (first batch): {logs['loss']:.4f}")

        def on_epoch_end(self, epoch, logs=None):
            print(f"loss at end of epoch {epoch + 1}: {logs['loss']:.4f}")

    hist = model.fit(
        train, validation_data=val, epochs=a.epochs, steps_per_epoch=steps,
        callbacks=[LossLog(), keras.callbacks.EarlyStopping("val_pr_auc", mode="max", patience=a.patience,
                                                 restore_best_weights=True, verbose=1)],
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    h = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
    best = max(range(len(h["val_pr_auc"])), key=h["val_pr_auc"].__getitem__)
    meta = {"spec": spec.SPEC, "seed": a.seed, "args": {k: str(v) for k, v in vars(a).items()},
            "best_epoch": best + 1, "best_val": {k: v[best] for k, v in h.items() if k.startswith("val_")},
            "history": h}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"saved {a.out} (best val PR-AUC {h['val_pr_auc'][best]:.4f} @ epoch {best + 1})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"error: {e!r}", file=sys.stderr)
        sys.exit(1)
