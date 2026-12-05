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

from disease.models import IMG_SIZE, MODELS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "okra_leaves"
OUT_DIR = ROOT / "models" / "disease"
RESULTS_DIR = ROOT / "results" / "disease"


def load_datasets(data_dir: Path, batch_size: int):
    common = dict(validation_split=0.2, seed=42, image_size=IMG_SIZE, batch_size=batch_size,
                  label_mode="int")
    train = tf.keras.utils.image_dataset_from_directory(data_dir, subset="training", **common)
    val = tf.keras.utils.image_dataset_from_directory(data_dir, subset="validation",
                                                      shuffle=False, **common)
    class_names = train.class_names
    auto = tf.data.AUTOTUNE
    return train.cache().prefetch(auto), val.cache().prefetch(auto), class_names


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


def train_one(name, train_ds, val_ds, class_names, epochs, pretrained) -> dict:
    print(f"\n=== {name} ===")
    builder = MODELS[name]
    model = builder(len(class_names)) if name == "lightweight_cnn" else \
        builder(len(class_names), pretrained=pretrained)
    lr = 1e-3 if (name == "lightweight_cnn" or pretrained) else 3e-4
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                                    restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4)],
    )

    y_true = np.concatenate([y.numpy() for _, y in val_ds])
    y_pred = model.predict(val_ds, verbose=0).argmax(axis=1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                    zero_division=0, output_dict=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUT_DIR / f"{name}.keras")
    export_tflite(model, OUT_DIR / f"{name}.tflite")
    plot_confusion(cm, class_names, f"{name} - validation", RESULTS_DIR / f"{name}_confusion.png")

    best = int(np.argmax(history.history["val_accuracy"]))
    metrics = {
        "model": name, "pretrained": bool(pretrained) if name != "lightweight_cnn" else False,
        "epochs_run": len(history.history["loss"]), "best_epoch": best + 1,
        "train_accuracy": round(float(history.history["accuracy"][best]), 4),
        "val_accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "params": int(model.count_params()),
        "cpu_ms_per_image": round(cpu_latency_ms(model), 1),
        "tflite_mb": round((OUT_DIR / f"{name}.tflite").stat().st_size / 1e6, 2),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": {c: {k: round(v, 4) for k, v in report[c].items()} for c in class_names},
    }
    (RESULTS_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{name}: val accuracy {metrics['val_accuracy']:.2%}, "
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
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(f"{args.data} not found - see README 'Leaf disease dataset'.")
    tf.keras.utils.set_random_seed(42)
    train_ds, val_ds, class_names = load_datasets(args.data, args.batch_size)
    print("Classes:", class_names)

    results = [train_one(m, train_ds, val_ds, class_names, args.epochs, not args.no_pretrained)
               for m in args.models]

    lines = ["| Model | Val accuracy | Macro F1 | Train accuracy | Params | CPU ms/image | TFLite MB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['model']} | {r['val_accuracy']:.2%} | {r['macro_f1']:.3f} | "
                     f"{r['train_accuracy']:.2%} | {r['params']:,} | {r['cpu_ms_per_image']} | {r['tflite_mb']} |")
    table = "\n".join(lines)
    (RESULTS_DIR / "comparison.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
