import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "boardings_lag_1",
    "boardings_lag_2",
    "boardings_lag_4",
    "rolling_mean_1h",
    "rolling_mean_4h",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_peak",
    "weather_rain_lag_1",
]
CATEGORICAL_FEATURES = ["route_id", "stop_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "target_boardings"


def build_features(stop_times: pd.DataFrame) -> pd.DataFrame:
    """Make one-step-ahead features using past observations only.

    The row timestamp is the target interval. Lag 1 is the prior interval;
    rolling windows are shifted first, so they cannot include the target.
    Calendar fields are known in advance. The synthetic weather observation
    is lagged as well; future observed weather is never used as a feature.
    """
    required = {"timestamp", "route_id", "stop_id", "boardings", "weather_rain"}
    missing = required.difference(stop_times.columns)
    if missing:
        raise ValueError("Missing required columns: {}".format(", ".join(sorted(missing))))
    data = stop_times.copy()
    data["timestamp"] = pd.to_datetime(data.timestamp)
    data = data.sort_values(["stop_id", "timestamp"]).reset_index(drop=True)
    grouped = data.groupby("stop_id", sort=False)
    data["target_boardings"] = data["boardings"]
    data["boardings_lag_1"] = grouped.boardings.shift(1)
    data["boardings_lag_2"] = grouped.boardings.shift(2)
    data["boardings_lag_4"] = grouped.boardings.shift(4)
    data["boardings_lag_96"] = grouped.boardings.shift(96)
    data["rolling_mean_1h"] = grouped.boardings.transform(
        lambda values: values.shift(1).rolling(4, min_periods=4).mean()
    )
    data["rolling_mean_4h"] = grouped.boardings.transform(
        lambda values: values.shift(1).rolling(16, min_periods=16).mean()
    )
    data["weather_rain_lag_1"] = grouped.weather_rain.shift(1).astype(float)
    data["hour"] = data.timestamp.dt.hour + data.timestamp.dt.minute / 60.0
    data["day_of_week"] = data.timestamp.dt.dayofweek
    data["is_weekend"] = (data.day_of_week >= 5).astype(int)
    data["is_peak"] = data.hour.between(7, 10, inclusive="left").astype(int) | data.hour.between(16, 20, inclusive="left").astype(int)
    data["is_peak"] = data["is_peak"].astype(int)
    return data.dropna(subset=FEATURES).reset_index(drop=True)


def chronological_split(
    features: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15
):
    """Split by ordered unique timestamps, never randomly."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must sum to less than one")
    timestamps = np.array(sorted(pd.to_datetime(features.timestamp).unique()))
    if len(timestamps) < 3:
        raise ValueError("At least three unique timestamps are required")
    train_end = max(1, int(len(timestamps) * train_fraction))
    validation_end = max(train_end + 1, int(len(timestamps) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(timestamps) - 1)
    train_cutoff, validation_cutoff = timestamps[train_end - 1], timestamps[validation_end - 1]
    timestamp = pd.to_datetime(features.timestamp)
    train = features.loc[timestamp <= train_cutoff].copy()
    validation = features.loc[(timestamp > train_cutoff) & (timestamp <= validation_cutoff)].copy()
    test = features.loc[timestamp > validation_cutoff].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition")
    assert train.timestamp.max() < validation.timestamp.min()
    assert validation.timestamp.max() < test.timestamp.min()
    return train, validation, test
