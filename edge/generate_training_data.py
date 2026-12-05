"""Simulate labelled soil readings for training the soil-status classifier.

The original prototype's training log was lost, so this script recreates a dataset
with the same inputs (soil moisture %, air temperature) and the same four classes.
Labels follow moisture boundaries that move up in hotter weather, plus sensor noise
so the classes overlap near the boundaries like real readings do.

Usage:  python -m edge.generate_training_data [--n 2000] [--out data/soil_training_data.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from edge import config


def label(moisture: np.ndarray, temp: np.ndarray) -> np.ndarray:
    shift = config.TEMP_SHIFT * (temp - config.REFERENCE_TEMP)
    b1, b2, b3 = (b + shift for b in config.MOISTURE_BOUNDARIES)
    idx = (moisture >= b1).astype(int) + (moisture >= b2) + (moisture >= b3)
    return np.array(config.SOIL_CLASSES)[idx]


def generate(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    moisture = rng.uniform(5, 100, n).round(1)
    temp = rng.uniform(18, 40, n).round(1)
    noisy = moisture + rng.normal(0, 1.5, n)          # label noise near the boundaries
    return pd.DataFrame({"soil_moisture": moisture, "temperature": temp,
                         "status": label(noisy, temp)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=config.TRAINING_DATA)
    args = ap.parse_args()

    df = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")
    print(df.status.value_counts().reindex(config.SOIL_CLASSES).to_string())


if __name__ == "__main__":
    main()
