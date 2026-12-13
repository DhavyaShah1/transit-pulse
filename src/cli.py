import argparse
import json
import subprocess
import sys

import joblib
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR
from src.data_gen.eda import create_eda
from src.data_gen.generator import generate_all
from src.models.evaluation import run_comparison
from src.models.inference import forecast_latest
from src.models.train import train_models
from src.optimizer.solver import solve_allocation


def _read_inputs():
    return (
        pd.read_csv(RAW_DIR / "stop_times.csv"),
        pd.read_csv(RAW_DIR / "fleet.csv"),
        pd.read_csv(RAW_DIR / "stops.csv"),
        pd.read_csv(RAW_DIR / "routes.csv"),
    )


def command_gen_data(args):
    tables = generate_all(days=args.days, seed=args.seed)
    plots = create_eda(tables["stop_times"])
    print("Synthetic stop-time sample:")
    print(tables["stop_times"].head(5).to_string(index=False))
    print("\nCreated {:,} stop-time rows; SQLite: {}".format(len(tables["stop_times"]), DB_PATH))
    print("EDA plots: {}".format(plots))
    print("Summary: {}".format(PROCESSED_DIR / "eda_summary.md"))


def command_train(_args):
    stop_times, _, _, _ = _read_inputs()
    metrics = train_models(stop_times)
    print("Synthetic-only held-out metrics; no real-world accuracy is claimed.")
    print("Best model (validation MAE): {}".format(metrics["best_model"]))
    print(pd.DataFrame(metrics["models"]).T[["mae", "rmse", "r2"]].to_string())
    print("Seasonal naive:", json.dumps(metrics["seasonal_naive"], indent=2))
    print("Classifier:", json.dumps(metrics["classifier"], indent=2))
    print("Full per-stop/time-of-day report: {}".format(PROCESSED_DIR / "model_metrics.json"))


def command_optimize(_args):
    stop_times, fleet, stops, routes = _read_inputs()
    forecasts = forecast_latest(stop_times)
    print("Next-interval synthetic forecasts:")
    print(forecasts[["stop_id", "route_id", "predicted_boardings", "demand_class", "uncertainty"]].head(8).to_string(index=False))
    result = solve_allocation(forecasts, fleet, stops, routes)
    print("\nCP-SAT allocation:")
    print(json.dumps(result, indent=2))
    comparison = run_comparison(stop_times, fleet, stops, routes)
    print("\nSynthetic held-out strategy comparison (same test rows):")
    print(
        comparison[
            [
                "strategy", "mae", "rmse", "synthetic_dispatch_unmet_demand",
                "synthetic_dispatch_actual_demand", "dispatch_scenarios",
            ]
        ].to_string(index=False)
    )
    print("Comparison saved: {}".format(PROCESSED_DIR / "evaluation_comparison.csv"))


def command_dashboard(_args):
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py"])


def command_agent(args):
    from src.agent.assistant import answer_question

    print(answer_question(args.question))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic bus dispatch decision-support prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    gen_parser = commands.add_parser("gen-data", help="generate synthetic CSV/SQLite data and EDA")
    gen_parser.add_argument("--days", type=int, default=60)
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.set_defaults(func=command_gen_data)
    train_parser = commands.add_parser("train", help="train forecasters and demand classifier")
    train_parser.set_defaults(func=command_train)
    optimize_parser = commands.add_parser("optimize", help="forecast, allocate buses, and compare strategies")
    optimize_parser.set_defaults(func=command_optimize)
    dashboard_parser = commands.add_parser("dashboard", help="launch the Streamlit dashboard")
    dashboard_parser.set_defaults(func=command_dashboard)
    agent_parser = commands.add_parser("agent", help="ask the constrained local data/policy assistant")
    agent_parser.add_argument("question")
    agent_parser.set_defaults(func=command_agent)
    args = parser.parse_args(argv)
    result = args.func(args)
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
