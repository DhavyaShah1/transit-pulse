import re
import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, ROOT
from src.models.inference import forecast_latest
from src.optimizer.solver import solve_allocation


NOTICE = "Synthetic demonstration only; not PMPML data or a real-world recommendation."


def get_stop_forecast(stop_query: str) -> str:
    stops = pd.read_csv(RAW_DIR / "stops.csv")
    match = stops.loc[
        (stops.stop_id.str.lower() == stop_query.lower())
        | (stops.stop_name.str.lower() == stop_query.lower())
    ]
    if match.empty:
        return "Stop is not present in the synthetic reference data; no count is available."
    forecasts = forecast_latest(pd.read_csv(RAW_DIR / "stop_times.csv"))
    row = forecasts.loc[forecasts.stop_id == match.iloc[0].stop_id].iloc[0]
    return (
        "{} ({}): forecast {:.1f} passengers for {}; class {}, model spread {:.2f} (not calibrated)."
    ).format(
        row.stop_name,
        row.stop_id,
        row.predicted_boardings,
        row.timestamp,
        row.demand_class,
        row.uncertainty,
    )


def get_bus_status(bus_query: str) -> str:
    fleet = pd.read_csv(RAW_DIR / "fleet.csv")
    match = fleet.loc[fleet.bus_id.str.lower() == bus_query.lower()]
    if match.empty:
        return "Bus is not present in the synthetic fleet; status is unavailable."
    row = match.iloc[0]
    return "{}: status {}, route {}, current stop {}, occupancy {}/{}; GPS age {} min.".format(
        row.bus_id, row.status, row.route_id, row.current_stop, row.occupancy, row.capacity, row.gps_age_minutes
    )


def run_allocation_solver() -> str:
    stop_times = pd.read_csv(RAW_DIR / "stop_times.csv")
    fleet = pd.read_csv(RAW_DIR / "fleet.csv")
    stops = pd.read_csv(RAW_DIR / "stops.csv")
    routes = pd.read_csv(RAW_DIR / "routes.csv")
    forecasts = forecast_latest(stop_times)
    result = solve_allocation(forecasts, fleet, stops, routes)
    if not result["assignments"]:
        return "Solver status {}. {} Unmet synthetic demand: {}.".format(
            result["status"], result["reason"], result["total_unmet_demand"]
        )
    details = [
        "{} → {} (ETA {} min; forecast {}): {}".format(
            item["bus_id"], item["stop_id"], item["eta_minutes"], item["forecast_demand"], item["rationale"]
        )
        for item in result["assignments"]
    ]
    return "Solver status {}. Unmet synthetic demand {}. {}".format(
        result["status"], result["total_unmet_demand"], " ".join(details)
    )


def _retrieve(query: str, top_k: int = 2):
    docs = []
    for path in (ROOT / "docs" / "data_dictionary.md", ROOT / "docs" / "dispatch_policy.md"):
        if path.exists():
            docs.extend((path.name, line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for filename, line in docs:
        tokens = set(re.findall(r"[a-z0-9]+", line.lower()))
        score = len(words & tokens)
        if score:
            scored.append((score, filename, line))
    return [(filename, line) for score, filename, line in sorted(scored, reverse=True)[:top_k]]


def answer_question(query: str) -> str:
    """Route questions only to the documented local data tools or retrieved docs."""
    lowered = query.lower()
    answer = None
    if any(token in lowered for token in ("allocate", "dispatch", "assign buses", "solver")):
        answer = run_allocation_solver()
    elif "bus" in lowered and any(token in lowered for token in ("status", "where", "gps")):
        fleet = pd.read_csv(RAW_DIR / "fleet.csv")
        bus_id = next((value for value in fleet.bus_id if value.lower() in lowered), None)
        answer = get_bus_status(bus_id) if bus_id else "Please use a known synthetic bus ID; no matching bus was specified."
    elif any(token in lowered for token in ("forecast", "demand", "boardings")):
        stops = pd.read_csv(RAW_DIR / "stops.csv")
        stop_id = next((value for value in stops.stop_id if value.lower() in lowered), None)
        stop_name = next((value for value in stops.stop_name if value.lower() in lowered), None)
        stop_query = stop_id or stop_name
        answer = get_stop_forecast(stop_query) if stop_query else "Please specify a known stop ID or exact synthetic stop name."
    if answer is not None:
        return "{} {}".format(answer, NOTICE)
    snippets = _retrieve(query)
    if snippets:
        return "Retrieved project documentation:\n" + "\n".join(
            "- {}: {}".format(filename, line) for filename, line in snippets
        ) + "\n" + NOTICE
    return (
        "I can retrieve documented synthetic-data definitions, stop forecasts, bus status, or run the constrained "
        "allocation solver. The requested information is not available in the local data or policy documents; "
        "I will not invent passenger counts or override solver constraints. " + NOTICE
    )
