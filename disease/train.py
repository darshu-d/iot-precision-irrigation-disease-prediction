"""Train and compare the leaf-disease models on the okra leaf images.

Expects data/okra_leaves/<class>/*.jpg with classes healthy, insect_damage and
yellow_vein_mosaic (see README for the download link). Saves for each model a Keras
file, a TFLite file, a confusion-matrix PNG and metrics, plus a comparison table.

Usage:
  python -m disease.train                          # all three models
  python -m disease.train --models lightweight_cnn --epochs 30
  python -m disease.train --no-pretrained          # no ImageNet download
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from disease.models import IMG_SIZE, MODELS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "okra_leaves"
OUT_DIR = ROOT / "models" / "disease"
RESULTS_DIR = ROOT / "results" / "disease"


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def split_files(data_dir: Path, val_size: float = 0.15, test_size: float = 0.15, seed: int = 42):
    """Stratified train / validation / test split of the image files.

    Every class keeps the same share in each split, and no image is in two splits.
    Validation is used for early stopping; test is only used once, for the final scores.
    """
    class_names = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    paths, labels = [], []
    for idx, name in enumerate(class_names):
        files = sorted(f for f in (data_dir / name).iterdir() if f.suffix.lower() in IMAGE_EXTS)
        paths += [str(f) for f in files]
        labels += [idx] * len(files)
    paths, labels = np.array(paths), np.array(labels)

    tr_p, rest_p, tr_y, rest_y = train_test_split(
        paths, labels, test_size=val_size + test_size, stratify=labels, random_state=seed)
    va_p, te_p, va_y, te_y = train_test_split(
        rest_p, rest_y, test_size=test_size / (val_size + test_size), stratify=rest_y,
        random_state=seed)

    splits = {"train": (tr_p, tr_y), "val": (va_p, va_y), "test": (te_p, te_y)}
    assert not (set(tr_p) & set(va_p) or set(tr_p) & set(te_p) or set(va_p) & set(te_p)), \
        "an image is in more than one split"
    for split, (_, y) in splits.items():
        counts = np.bincount(y, minlength=len(class_names))
        assert counts.min() > 0, f"{split} split is missing a class: {dict(zip(class_names, counts))}"
    return splits, class_names


def _decode(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(tf.round(img), tf.uint8), label       # uint8 keeps the cache small


def make_dataset(paths, labels, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda x, y: (tf.cast(x, tf.float32), y))
    return ds.prefetch(tf.data.AUTOTUNE)


def load_datasets(data_dir: Path, batch_size: int):
    splits, class_names = split_files(data_dir)
    print("Images per class:")
    print(f"  {'class':<20}{'train':>7}{'val':>6}{'test':>6}")
    for i, name in enumerate(class_names):
        row = [int((splits[s][1] == i).sum()) for s in ("train", "val", "test")]
        print(f"  {name:<20}{row[0]:>7}{row[1]:>6}{row[2]:>6}")
    tr_y = splits["train"][1]
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=tr_y)
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    return (make_dataset(*splits["train"], batch_size, shuffle=True),
            make_dataset(*splits["val"], batch_size, shuffle=False),
            make_dataset(*splits["test"], batch_size, shuffle=False),
            class_names, class_weight,
            {s: len(splits[s][1]) for s in splits})


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_tflite(model: tf.keras.Model, path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    path.write_bytes(converter.convert())


def cpu_latency_ms(model: tf.keras.Model, runs: int = 20) -> float:
    x = np.random.rand(1, *IMG_SIZE, 3).astype("float32") * 255
    model.predict(x, verbose=0)                    # warm-up
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(x, verbose=0)
    return (time.perf_counter() - start) / runs * 1000


def _callbacks(patience: int = 8):
    return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4)]


def _backbone(model: tf.keras.Model):
    return next((l for l in model.layers if isinstance(l, tf.keras.Model)
                 and l.name != "augmentation"), None)


def train_one(name, train_ds, val_ds, test_ds, class_names, class_weight, epochs, pretrained,
              fine_tune_epochs) -> dict:
    print(f"\n=== {name} ===")
    builder = MODELS[name]
    is_transfer = name != "lightweight_cnn"
    model = builder(len(class_names), pretrained=pretrained) if is_transfer else \
        builder(len(class_names))
    # Frozen ImageNet backbones can take 1e-3; networks trained from scratch need a gentler rate.
    lr = 1e-3 if (is_transfer and pretrained) else 5e-4
    loss = "sparse_categorical_crossentropy"
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss, metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        class_weight=class_weight,
                        callbacks=_callbacks(patience=8 if (is_transfer and pretrained) else 12))
    hist = {k: list(v) for k, v in history.history.items()}

    # Fine-tuning: unfreeze the top of the ImageNet backbone and train slowly.
    base = _backbone(model) if (is_transfer and pretrained and fine_tune_epochs) else None
    if base is not None:
        base.trainable = True
        n_frozen = int(len(base.layers) * 0.7)
        for layer in base.layers[:n_frozen]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        print(f"Fine-tuning top {len(base.layers) - n_frozen} backbone layers at lr 1e-5")
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=loss, metrics=["accuracy"])
        ft = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                       class_weight=class_weight, callbacks=_callbacks(patience=5))
        for k, v in ft.history.items():
            hist.setdefault(k, []).extend(v)

    val_acc = float(model.evaluate(val_ds, verbose=0)[1])
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                    zero_division=0, output_dict=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUT_DIR / f"{name}.keras")
    export_tflite(model, OUT_DIR / f"{name}.tflite")
    plot_confusion(cm, class_names, f"{name} - test set", RESULTS_DIR / f"{name}_confusion.png")

    best = int(np.argmin(hist["val_loss"]))
    metrics = {
        "model": name, "pretrained": bool(pretrained) if is_transfer else False,
        "fine_tuned": base is not None,
        "epochs_run": len(hist["loss"]), "best_epoch": best + 1,
        "train_accuracy": round(float(hist["accuracy"][best]), 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "params": int(model.count_params()),
        "cpu_ms_per_image": round(cpu_latency_ms(model), 1),
        "tflite_mb": round((OUT_DIR / f"{name}.tflite").stat().st_size / 1e6, 2),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": {c: {k: round(v, 4) for k, v in report[c].items()} for c in class_names},
    }
    (RESULTS_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{name}: test accuracy {metrics['test_accuracy']:.2%}, macro F1 {metrics['macro_f1']:.3f}, "
          f"{metrics['cpu_ms_per_image']} ms/image on this CPU")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="train the transfer models from scratch (no ImageNet weights)")
    ap.add_argument("--fine-tune-epochs", type=int, default=15,
                    help="extra epochs with the top of the ImageNet backbone unfrozen (0 = skip)")
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(f"{args.data} not found - see README 'Leaf disease dataset'.")
    tf.keras.utils.set_random_seed(42)
    train_ds, val_ds, test_ds, class_names, class_weight, sizes = load_datasets(args.data,
                                                                               args.batch_size)
    print("Classes:", class_names, "| class weights:",
          {class_names[i]: round(w, 2) for i, w in class_weight.items()})

    results = [train_one(m, train_ds, val_ds, test_ds, class_names, class_weight, args.epochs,
                         not args.no_pretrained, args.fine_tune_epochs)
               for m in args.models]

    lines = [f"Stratified split: {sizes['train']} train / {sizes['val']} val / {sizes['test']} test images. "
             "Test accuracy and macro F1 are on the held-out test set.", "",
             "| Model | Test accuracy | Macro F1 | Val accuracy | Train accuracy | Params | CPU ms/image | TFLite MB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['model']} | {r['test_accuracy']:.2%} | {r['macro_f1']:.3f} | "
                     f"{r['val_accuracy']:.2%} | {r['train_accuracy']:.2%} | {r['params']:,} | "
                     f"{r['cpu_ms_per_image']} | {r['tflite_mb']} |")
    table = "\n".join(lines)
    (RESULTS_DIR / "comparison.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
