import pandas as pd

from src.features.pipeline import build_features, chronological_split


def _series():
    times = pd.date_range("2025-01-06", periods=30, freq="15min")
    return pd.DataFrame(
        {
            "timestamp": times,
            "route_id": "R01",
            "stop_id": "S01",
            "boardings": list(range(30)),
            "weather_rain": [False] * 30,
        }
    )


def test_features_use_only_observations_before_target_interval():
    data = _series()
    original = build_features(data)
    modified = data.copy()
    target_time = modified.timestamp.iloc[20]
    modified.loc[modified.timestamp == target_time, "boardings"] = 9999
    changed = build_features(modified)
    original_row = original.loc[original.timestamp == target_time].iloc[0]
    changed_row = changed.loc[changed.timestamp == target_time].iloc[0]
    for column in ("boardings_lag_1", "boardings_lag_2", "boardings_lag_4", "rolling_mean_1h", "rolling_mean_4h"):
        assert original_row[column] == changed_row[column]
    assert original_row.target_boardings != changed_row.target_boardings


def test_chronological_split_is_ordered_and_disjoint():
    features = build_features(_series())
    train, validation, test = chronological_split(features)
    assert train.timestamp.max() < validation.timestamp.min()
    assert validation.timestamp.max() < test.timestamp.min()


def test_daily_seasonal_naive_uses_previous_day_same_interval():
    times = pd.date_range("2025-01-06", periods=200, freq="15min")
    data = pd.DataFrame(
        {
            "timestamp": times,
            "route_id": "R01",
            "stop_id": "S01",
            "boardings": list(range(200)),
            "weather_rain": [False] * 200,
        }
    )
    features = build_features(data)
    row = features.loc[features.timestamp == times[150]].iloc[0]
    assert row.boardings_lag_96 == data.loc[data.timestamp == times[54], "boardings"].iloc[0]
