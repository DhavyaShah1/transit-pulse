import numpy as np

from src.data_gen.generator import generate_stop_times
from src.models.train import train_models


def test_training_produces_finite_metrics_and_artifacts(tmp_path):
    data = generate_stop_times(days=7, seed=13)
    data = data.loc[data.stop_id.isin(["S01", "S02"])].copy()
    metrics = train_models(data, output_dir=tmp_path)
    assert set(metrics["models"]) == {"linear_regression", "random_forest", "xgboost"}
    assert metrics["best_model"] in metrics["models"]
    assert metrics["rows"]["train"] > metrics["rows"]["validation"] > 0
    for model_metrics in metrics["models"].values():
        assert np.isfinite(model_metrics["mae"])
        assert np.isfinite(model_metrics["rmse"])
        assert model_metrics["per_stop"]
        assert set(model_metrics["per_time_of_day"]) == {"peak", "off_peak"}
    assert metrics["classifier"]["classes"] == ["low", "medium", "high"]
    assert metrics["seasonal_naive"]["per_time_of_day"]
    assert (tmp_path / "best_demand_model.joblib").exists()
    assert (tmp_path / "model_metrics.json").exists()
    assert (tmp_path / "demand_classifier.joblib").stat().st_size < 100 * 1024 * 1024
    assert (tmp_path / "regression_models.joblib").stat().st_size < 100 * 1024 * 1024
