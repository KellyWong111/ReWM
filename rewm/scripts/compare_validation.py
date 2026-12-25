#!/usr/bin/env python3
"""Compare controller selections from saved IDM histories without running rollouts."""
import argparse
import json
import math
from pathlib import Path


def compare(history):
    # Histories predating the reduction flag used the mean of the batch means.
    mode = history.get("validation_reduction", "legacy")
    selected = history["val_loss"]
    legacy = history.get("val_loss_legacy", selected if mode == "legacy" else None)
    rows = history["val_mse_per_dim"]
    if (not legacy or len(legacy) != len(selected) or len(rows) != len(selected)
            or not rows[0] or any(len(row) != len(rows[0]) for row in rows)):
        raise ValueError("Expected complete per-epoch validation and per-dimension losses")
    sample = [math.fsum(row) / len(row) for row in rows]
    if not all(math.isfinite(x) for series in (legacy, sample) for x in series):
        raise ValueError("Non-finite validation history")
    losses = {"legacy": legacy, "sample": sample}
    if mode not in losses or selected != losses[mode]:
        raise ValueError("Inconsistent selection history")
    # Training retains the earliest minimum. The display uses one-based epochs.
    best = {key: values.index(min(values)) + 1 for key, values in losses.items()}
    return dict(epochs=len(selected), recorded_reduction=mode, best_epoch=best,
                changed=best["sample"] != best["legacy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, nargs="+")
    for path in parser.parse_args().histories:
        print(json.dumps(dict(path=str(path), **compare(json.loads(path.read_text())))))
