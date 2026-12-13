import joblib
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.features.pipeline import FEATURES, build_features

def forecast_latest(stop_times: pd.DataFrame, model_dir=PROCESSED_DIR) -> pd.DataFrame:
    """Forecast the next 15-minute interval for every stop using recent history."""
    data = stop_times.copy()
    data["timestamp"] = pd.to_datetime(data.timestamp)
    latest = data.sort_values("timestamp").groupby("stop_id", as_index=False).tail(1).copy()
    future = latest.copy()
    future["timestamp"] = future.timestamp + pd.Timedelta(minutes=15)
    future["boardings"] = np.nan
    future["weather_rain"] = False
    future["event_spike"] = False
    augmented = pd.concat([data, future], ignore_index=True)
    features = build_features(augmented)
    future_features = features.loc[features.timestamp.isin(future.timestamp)].copy()
    if future_features.empty or len(future_features) != future.stop_id.nunique():
        raise ValueError("Insufficient continuous history to construct forecasts for every stop")

    best_model = joblib.load(model_dir / "best_demand_model.joblib")
    prediction = np.clip(best_model.predict(future_features[FEATURES]), 0, None)
    regression_models = joblib.load(model_dir / "regression_models.joblib")
    model_predictions = np.vstack(
        [np.clip(model.predict(future_features[FEATURES]), 0, None) for model in regression_models.values()]
    )
    # This ensemble spread is descriptive disagreement, not a calibrated interval.
    uncertainty = model_predictions.std(axis=0)
    classifier_bundle = joblib.load(model_dir / "demand_classifier.joblib")
    classifier = classifier_bundle["model"]
    predicted_class = classifier.predict(future_features[FEATURES])
    result = future_features[["timestamp", "route_id", "stop_id", "stop_name", "stop_sequence"]].copy()
    result["predicted_boardings"] = prediction
    result["uncertainty"] = uncertainty
    result["demand_class"] = predicted_class
    result["forecast_method"] = "best chronological holdout model"
    result["uncertainty_method"] = "standard deviation across three regressors; not calibrated"
    return result.reset_index(drop=True)
