import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import PROCESSED_DIR
from src.features.pipeline import FEATURES, TARGET, build_features, chronological_split
from src.optimizer.solver import solve_allocation


def run_comparison(
    stop_times: pd.DataFrame,
    fleet: pd.DataFrame,
    stops: pd.DataFrame,
    routes: pd.DataFrame,
    output_dir: Path = PROCESSED_DIR,
):
    """Compare forecast strategies on identical held-out rows and dispatch windows."""
    features = build_features(stop_times).dropna(subset=[TARGET]).reset_index(drop=True)
    train, _, test = chronological_split(features)
    best_model = joblib.load(output_dir / "best_demand_model.joblib")
    threshold = float(train[TARGET].quantile(0.75))
    test = test.copy()
    strategies = {
        "seasonal_naive_baseline": np.clip(test["boardings_lag_96"].to_numpy(), 0, None),
        "simple_threshold_rule": np.maximum(
            0,
            test["boardings_lag_1"].to_numpy()
            * np.where(test["boardings_lag_1"].to_numpy() >= threshold, 1.25, 0.80)
            * np.where(test["is_peak"].to_numpy() == 1, 1.10, 1.0),
        ),
        "ml_forecast_plus_cp_sat": np.clip(best_model.predict(test[FEATURES]), 0, None),
    }
    test["date"] = pd.to_datetime(test.timestamp).dt.date
    daily_snapshots = []
    for _, day in test.groupby("date", sort=True):
        morning = day.loc[pd.to_datetime(day.timestamp).dt.hour == 8]
        snapshot_time = morning.timestamp.min() if not morning.empty else day.timestamp.min()
        daily_snapshots.append(day.loc[day.timestamp == snapshot_time])

    dispatch_unmet = {name: 0 for name in strategies}
    dispatch_actual_demand = {name: 0 for name in strategies}
    solver_scenarios = {name: 0 for name in strategies}
    for snapshot in daily_snapshots:
        for name, predictions in strategies.items():
            aligned = pd.Series(predictions, index=test.index)
            forecast = snapshot[["stop_id", "route_id"]].copy()
            forecast["predicted_boardings"] = aligned.loc[snapshot.index].to_numpy()
            result = solve_allocation(forecast, fleet, stops, routes)
            actual_by_stop = snapshot.groupby("stop_id")[TARGET].sum().to_dict()
            assigned_capacity = {}
            for assignment in result["assignments"]:
                assigned_capacity[assignment["stop_id"]] = (
                    assigned_capacity.get(assignment["stop_id"], 0) + assignment["capacity"]
                )
            actual_total = int(sum(actual_by_stop.values()))
            actual_unmet = sum(
                max(0, int(actual_load) - assigned_capacity.get(stop_id, 0))
                for stop_id, actual_load in actual_by_stop.items()
            )
            dispatch_unmet[name] += int(actual_unmet)
            dispatch_actual_demand[name] += actual_total
            solver_scenarios[name] += 1

    report_rows = []
    for name, predictions in strategies.items():
        report_rows.append(
            {
                "strategy": name,
                "heldout_rows": len(test),
                "heldout_dates": int(test.date.nunique()),
                "heldout_start": str(test.timestamp.min()),
                "heldout_end": str(test.timestamp.max()),
                "mae": float(mean_absolute_error(test[TARGET], predictions)),
                "rmse": float(np.sqrt(mean_squared_error(test[TARGET], predictions))),
                "synthetic_dispatch_unmet_demand": dispatch_unmet[name],
                "synthetic_dispatch_actual_demand": dispatch_actual_demand[name],
                "dispatch_scenarios": solver_scenarios[name],
                "dispatch_method": (
                    "CP-SAT; realized held-out load not covered by assigned available bus capacity; "
                    "one 08:00 snapshot per held-out date; fleet resets per scenario"
                ),
                "data_notice": "Synthetic-only comparison; no real-world accuracy is claimed.",
            }
        )
    report = pd.DataFrame(report_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_dir / "evaluation_comparison.csv", index=False)
    (output_dir / "evaluation_comparison.json").write_text(
        json.dumps(report_rows, indent=2), encoding="utf-8"
    )
    return report
