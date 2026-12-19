import numpy as np
import pandas as pd

from src.train import evaluate


def test_preprocess_output(fitted_pipeline, train_data):
    X, _ = train_data
    transformed = fitted_pipeline.named_steps["preprocess"].transform(X)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    # строк столько же, пропусков после imputer нет
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()
    # 5 числовых колонок плюс one-hot для категорий
    assert transformed.shape[1] > 5


def test_numeric_features_are_scaled(fitted_pipeline, train_data):
    X, _ = train_data
    transformed = fitted_pipeline.named_steps["preprocess"].transform(X)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    numeric = transformed[:, :5]
    assert np.allclose(numeric.mean(axis=0), 0, atol=1e-6)


def test_predictions_count_and_values(fitted_pipeline, train_data):
    X, _ = train_data
    pred = fitted_pipeline.predict(X)
    assert len(pred) == len(X)
    assert np.isfinite(pred).all()
    # модель учится на log1p(price), после expm1 цена всегда положительная
    assert (pred > 0).all()


def test_unknown_category_and_missing_values(fitted_pipeline, train_data):
    X, _ = train_data
    row = X.iloc[[0]].copy()
    row["neighbourhood_cleansed"] = "Новый район"
    row["bedrooms"] = np.nan
    pred = fitted_pipeline.predict(row)
    assert len(pred) == 1 and pred[0] > 0


def test_evaluate_returns_metrics(fitted_pipeline, train_data):
    X, y = train_data
    metrics = evaluate(fitted_pipeline, X, y)
    assert set(metrics) == {"mae", "rmse", "r2"}
    assert metrics["mae"] >= 0 and metrics["rmse"] >= metrics["mae"]
