import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DB_PATH, RAW_DIR

# Synthetic source boundary: replace these builders with an authorized, validated
# PMPML feed adapter while keeping the documented normalized table schemas stable.
ROUTE_SPECS = [
    ("R01", "Riverbend–Market Loop", 1.25),
    ("R02", "Hillview–Civic Centre", 0.92),
    ("R03", "Garden–University Link", 1.12),
    ("R04", "Eastfield–Old Town", 1.38),
    ("R05", "Lakeside–Workshop Road", 0.82),
]
STOP_WORDS = [
    ["Riverbend", "Mill Junction", "Central Bazaar", "Library Square", "Garden Gate", "Market End"],
    ["Hillview", "Oak Circle", "Civic Centre", "Arts Quarter", "North Gate", "Stonebridge"],
    ["Garden East", "Museum Lane", "College Square", "University Gate", "Tech Park", "West Meadow"],
    ["Eastfield", "Canal Crossing", "Clocktower", "Old Town Hall", "Depot Road", "Amber Chowk"],
    ["Lakeside", "Willow Park", "Workshop Road", "South Arcade", "Maple Junction", "Orchard End"],
]


def build_reference_tables(seed: int = 42):
    """Create fictional route, stop, and fleet reference tables."""
    rng = np.random.default_rng(seed)
    stops = []
    routes = []
    for route_index, (route_id, route_name, base_demand) in enumerate(ROUTE_SPECS):
        ids = []
        for sequence, name in enumerate(STOP_WORDS[route_index], start=1):
            stop_id = "S{:02d}".format(route_index * 6 + sequence)
            ids.append(stop_id)
            stops.append(
                {
                    "stop_id": stop_id,
                    "stop_name": name,
                    "route_id": route_id,
                    "stop_sequence": sequence,
                    "latitude": round(18.47 + route_index * 0.007 + sequence * 0.0012, 6),
                    "longitude": round(73.82 + route_index * 0.006 + sequence * 0.0011, 6),
                }
            )
        travel = rng.integers(5, 13, size=5).tolist()
        routes.append(
            {
                "route_id": route_id,
                "route_name": route_name,
                "stop_ids": json.dumps(ids),
                "inter_stop_travel_minutes": json.dumps(travel),
                "base_demand_index": base_demand,
            }
        )
    stops_df = pd.DataFrame(stops)
    routes_df = pd.DataFrame(routes)
    fleet = []
    for route_id in routes_df["route_id"]:
        route_stops = stops_df.loc[stops_df.route_id == route_id]
        for bus_number in range(1, 5):
            stop = route_stops.iloc[int(rng.integers(0, len(route_stops)))]
            capacity = int(rng.choice([35, 40, 45, 50]))
            fleet.append(
                {
                    "bus_id": "{}-B{:02d}".format(route_id, bus_number),
                    "capacity": capacity,
                    "route_id": route_id,
                    "current_stop": stop.stop_id,
                    "occupancy": int(rng.integers(0, max(1, capacity // 2))),
                    "latitude": stop.latitude + float(rng.normal(0, 0.00015)),
                    "longitude": stop.longitude + float(rng.normal(0, 0.00015)),
                    "status": "maintenance" if rng.random() < 0.06 else "active",
                    "gps_age_minutes": int(rng.choice([1, 2, 4, 8, 12, 35, 60], p=[.18, .18, .18, .18, .12, .10, .06])),
                }
            )
    return stops_df, routes_df, pd.DataFrame(fleet)


def generate_stop_times(
    days: int = 60,
    seed: int = 42,
    start_date: str = "2025-01-06",
) -> pd.DataFrame:
    """Generate structured synthetic 15-minute stop-time observations."""
    if days < 2:
        raise ValueError("days must be at least 2 for chronological evaluation")
    rng = np.random.default_rng(seed)
    stops, routes, _ = build_reference_tables(seed)
    timestamps = pd.date_range(start=start_date, periods=days * 96, freq="15min")
    route_demand = routes.set_index("route_id")["base_demand_index"].to_dict()
    stop_factor = dict(zip(stops.stop_id, rng.uniform(0.65, 1.55, len(stops))))
    event_spikes = rng.random(len(timestamps) * len(stops)) < 0.02
    records = []
    event_idx = 0
    for row in stops.itertuples(index=False):
        hours = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
        weekday = timestamps.dayofweek.to_numpy() < 5
        morning_peak = np.exp(-0.5 * ((hours - 8.25) / 1.35) ** 2)
        evening_peak = np.exp(-0.5 * ((hours - 17.75) / 1.65) ** 2)
        midday = np.exp(-0.5 * ((hours - 13.0) / 2.8) ** 2)
        shape = 0.35 + 1.55 * morning_peak + 1.75 * evening_peak + 0.48 * midday
        day_factor = np.where(weekday, 1.0, 0.68)
        rain = rng.random(len(timestamps)) < 0.11
        is_event = event_spikes[event_idx : event_idx + len(timestamps)]
        event_idx += len(timestamps)
        rain_factor = np.where(rain, 0.76, 1.0)
        event_factor = np.where(is_event, 2.8, 1.0)
        route_factor = route_demand[row.route_id]
        stop_position_factor = 1.22 if row.stop_sequence in (1, 6) else 1.0
        rate = (
            1.4
            * route_factor
            * stop_factor[row.stop_id]
            * stop_position_factor
            * shape
            * day_factor
            * rain_factor
            * event_factor
        )
        # A small AR component gives neighboring intervals persistent demand
        # around the deterministic timetable/peak profile.
        boardings = np.empty(len(rate), dtype=int)
        previous = float(rate[0])
        for index, expected in enumerate(rate):
            conditional_rate = max(0.1, 0.72 * expected + 0.28 * previous)
            boardings[index] = rng.poisson(conditional_rate)
            previous = float(boardings[index])
        # Alightings are correlated with local synthetic boarding volume.
        alight_rate = np.maximum(0.25, boardings * rng.uniform(0.72, 1.05, len(timestamps)))
        alightings = rng.poisson(alight_rate)
        records.extend(
            {
                "timestamp": timestamp.isoformat(),
                "route_id": row.route_id,
                "stop_id": row.stop_id,
                "stop_name": row.stop_name,
                "stop_sequence": row.stop_sequence,
                "boardings": int(board),
                "alightings": int(alight),
                "weather_rain": bool(rain_flag),
                "event_spike": bool(event_flag),
            }
            for timestamp, board, alight, rain_flag, event_flag in zip(
                timestamps, boardings, alightings, rain, is_event
            )
        )
    return pd.DataFrame.from_records(records).sort_values(["timestamp", "route_id", "stop_sequence"]).reset_index(drop=True)


def write_outputs(
    stop_times: pd.DataFrame,
    stops: pd.DataFrame,
    routes: pd.DataFrame,
    fleet: pd.DataFrame,
    output_dir: Path = RAW_DIR,
    db_path: Path = DB_PATH,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tables = {
        "stop_times": stop_times,
        "stops": stops,
        "routes": routes,
        "fleet": fleet,
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / "{}.csv".format(name), index=False)
    with sqlite3.connect(db_path) as connection:
        for name, frame in tables.items():
            frame.to_sql(name, connection, if_exists="replace", index=False)
        connection.execute(
            """CREATE TABLE IF NOT EXISTS dispatch_decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('approve', 'reject', 'edit')),
                assignment_json TEXT NOT NULL
            )"""
        )


def generate_all(days: int = 60, seed: int = 42, output_dir: Path = RAW_DIR, db_path: Path = DB_PATH):
    stops, routes, fleet = build_reference_tables(seed)
    stop_times = generate_stop_times(days=days, seed=seed)
    write_outputs(stop_times, stops, routes, fleet, output_dir=output_dir, db_path=db_path)
    return {"stop_times": stop_times, "stops": stops, "routes": routes, "fleet": fleet}
