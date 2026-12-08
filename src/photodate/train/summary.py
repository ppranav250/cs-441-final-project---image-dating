"""One table of every finished Stage 4 run: spec, best val metrics and test metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from photodate.atomic import write_csv


def summary_table(results_dir: Path) -> pd.DataFrame:
    """One row per (run, decoder), sorted by validation MAE."""
    rows: list[dict[str, Any]] = []
    for path in sorted((results_dir / "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        test_path = results_dir / "test_metrics" / path.name
        test = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else {}
        for decoder, best in record["best"].items():
            row: dict[str, Any] = {"run_id": record["run_id"], "decoder": decoder, **record["spec"]}
            row["minutes"] = round(record["seconds"] / 60, 1)
            row["best_epoch"] = best["epoch"]
            row.update({f"val_{k}": best[k] for k in ("mae", "within10", "decade_acc")})
            for key, prefix in ((decoder, "test"), (f"{decoder}_gray", "test_gray")):
                if key in test:
                    row.update(
                        {f"{prefix}_{k}": test[key][k] for k in ("mae", "within10", "decade_acc")}
                    )
                    if prefix == "test":
                        row["test_mae_ci95"] = "[{:.2f}, {:.2f}]".format(*test[key]["mae_ci95"])
            rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.sort_values("val_mae").reset_index(drop=True) if not frame.empty else frame


def write_summary(results_dir: Path) -> Path:
    out = results_dir / "summary.csv"
    write_csv(out, summary_table(results_dir))
    return out
