import numpy as np

from src.train import load_pipeline, save_pipeline


def test_save_and_load_give_same_predictions(fitted_pipeline, train_data, tmp_path):
    X, _ = train_data
    path = tmp_path / "models" / "model.pkl"

    save_pipeline(fitted_pipeline, path)
    assert path.exists()

    loaded = load_pipeline(path)
    np.testing.assert_allclose(loaded.predict(X), fitted_pipeline.predict(X))
