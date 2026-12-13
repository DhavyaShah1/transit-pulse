import sqlite3

import pandas as pd

from src.data_gen.generator import generate_all, generate_stop_times, write_outputs


def test_generator_has_routes_stops_and_nonrandom_structure():
    data = generate_stop_times(days=14, seed=7)
    assert len(data) == 14 * 96 * 30
    assert data.stop_id.nunique() == 30
    assert data.route_id.nunique() == 5
    assert 0.01 < data.event_spike.mean() < 0.03
    data["hour"] = pd.to_datetime(data.timestamp).dt.hour
    morning = data.loc[data.hour.between(7, 9), "boardings"].mean()
    night = data.loc[data.hour.between(1, 3), "boardings"].mean()
    weekend = data.loc[pd.to_datetime(data.timestamp).dt.dayofweek >= 5, "boardings"].mean()
    weekday = data.loc[pd.to_datetime(data.timestamp).dt.dayofweek < 5, "boardings"].mean()
    assert morning > night
    assert weekend < weekday
    one_stop = data.loc[data.stop_id == "S01", "boardings"]
    assert one_stop.autocorr(lag=1) > 0.2


def test_generator_writes_csv_and_sqlite(tmp_path):
    tables = generate_all(days=2, seed=5, output_dir=tmp_path / "raw", db_path=tmp_path / "test.sqlite")
    assert (tmp_path / "raw" / "stop_times.csv").exists()
    with sqlite3.connect(tmp_path / "test.sqlite") as connection:
        rows = connection.execute("SELECT COUNT(*) FROM stop_times").fetchone()[0]
        assert rows == len(tables["stop_times"])
        assert connection.execute("SELECT COUNT(*) FROM stops").fetchone()[0] == 30
