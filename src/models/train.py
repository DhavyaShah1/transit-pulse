import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import PROCESSED_DIR, RAW_DIR
from src.features.pipeline import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, build_features, chronological_split


def _pipeline(regressor):
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", regressor)])


def _regressors():
    return {
        "linear_regression": _pipeline(LinearRegression()),
        "random_forest": _pipeline(
            RandomForestRegressor(
                n_estimators=40,
                max_depth=14,
                min_samples_leaf=5,
                max_features=0.9,
                n_jobs=-1,
                random_state=42,
            )
        ),
        "xgboost": _pipeline(
            XGBRegressor(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                n_jobs=2,
                random_state=42,
                verbosity=0,
            )
        ),
    }


def _scores(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else 0.0,
    }


def _breakdown(frame, predicted, column):
    values = frame[[TARGET, column]].copy()
    values["prediction"] = predicted
    report = {}
    for key, group in values.groupby(column):
        report[str(key)] = _scores(group[TARGET], group.prediction)
    return report


def train_models(stop_times: pd.DataFrame, output_dir: Path = PROCESSED_DIR):
    """Fit baselines and ML models with chronological train/validation/test data."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features = build_features(stop_times)
    features = features.dropna(subset=[TARGET]).reset_index(drop=True)
    train, validation, test = chronological_split(features)
    x_train, y_train = train[FEATURES], train[TARGET]
    models = _regressors()
    validation_mae = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        validation_mae[name] = float(mean_absolute_error(validation[TARGET], model.predict(validation[FEATURES])))
    best_name = min(validation_mae, key=validation_mae.get)
    metrics = {
        "data_notice": "Synthetic-only metrics; no real-world accuracy is claimed.",
        "forecast_horizon_minutes": 15,
        "split_method": "chronological 70/15/15 by target timestamp",
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "time_ranges": {
            "train_end": str(train.timestamp.max()),
            "validation_start": str(validation.timestamp.min()),
            "validation_end": str(validation.timestamp.max()),
            "test_start": str(test.timestamp.min()),
            "test_end": str(test.timestamp.max()),
        },
        "validation_mae": validation_mae,
        "best_model": best_name,
        "models": {},
        "classifier": {},
    }
    test_predictions = {}
    bucketed = test.copy()
    bucketed["time_of_day"] = np.where(
        bucketed.hour.between(7, 10, inclusive="left") | bucketed.hour.between(16, 20, inclusive="left"),
        "peak",
        "off_peak",
    )
    for name, model in models.items():
        prediction = np.clip(model.predict(test[FEATURES]), 0, None)
        test_predictions[name] = prediction
        metrics["models"][name] = {
            **_scores(test[TARGET], prediction),
            "per_stop": _breakdown(test, prediction, "stop_id"),
            "per_time_of_day": _breakdown(bucketed, prediction, "time_of_day"),
        }
    naive_prediction = np.clip(test["boardings_lag_96"].to_numpy(), 0, None)
    naive_bucketed = bucketed.copy()
    metrics["seasonal_naive"] = {
        **_scores(test[TARGET], naive_prediction),
        "per_stop": _breakdown(test, naive_prediction, "stop_id"),
        "per_time_of_day": _breakdown(naive_bucketed, naive_prediction, "time_of_day"),
    }

    best_model = models[best_name]
    joblib.dump(best_model, output_dir / "best_demand_model.joblib")
    joblib.dump(models, output_dir / "regression_models.joblib")
    train_quantiles = y_train.quantile([1 / 3, 2 / 3]).to_list()
    if train_quantiles[0] == train_quantiles[1]:
        train_quantiles[1] = train_quantiles[0] + 1
    classifier = _pipeline(
        RandomForestClassifier(
            n_estimators=40,
            max_depth=12,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=42,
        )
    )
    # Use the same feature preprocessing while replacing the final estimator.
    classifier.fit(x_train, pd.cut(y_train, [-np.inf, *train_quantiles, np.inf], labels=["low", "medium", "high"]))
    classes = pd.cut(test[TARGET], [-np.inf, *train_quantiles, np.inf], labels=["low", "medium", "high"])
    class_prediction = classifier.predict(test[FEATURES])
    metrics["classifier"] = {
        "thresholds_from_training_tertiles": [float(x) for x in train_quantiles],
        "test_accuracy": float(accuracy_score(classes, class_prediction)),
        "classes": ["low", "medium", "high"],
    }
    joblib.dump(
        {"model": classifier, "thresholds": train_quantiles, "classes": ["low", "medium", "high"]},
        output_dir / "demand_classifier.joblib",
    )
    metrics["feature_columns"] = FEATURES
    (output_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    features.to_csv(output_dir / "features.csv", index=False)
    prediction_frame = test[["timestamp", "route_id", "stop_id", TARGET]].copy()
    for name, prediction in test_predictions.items():
        prediction_frame[name] = prediction
    prediction_frame["seasonal_naive"] = naive_prediction
    prediction_frame.to_csv(output_dir / "heldout_predictions.csv", index=False)
    return metrics


def load_and_train():
    return train_models(pd.read_csv(RAW_DIR / "stop_times.csv"))
