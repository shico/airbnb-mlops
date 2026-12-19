"""обучение модели для docker

делает то же, что notebooks/02_pipeline.ipynb, только без jupyter
читает csv из S3, обучает pipeline, считает метрики и сохраняет model.pkl
функции отсюда используют 03_mlflow.ipynb и тесты в tests/
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# все как в тетрадках, чтобы модель получилась та же
random_state = 42
target = "price"
numeric_features = ["accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
categorical_features = ["neighbourhood_cleansed", "property_type", "room_type"]
features = numeric_features + categorical_features
max_price = 2000


def read_s3_csv():
    required = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise ValueError("заполните .env: " + ", ".join(missing))
    # boto3 импортирую здесь, чтобы тестам и ноутбукам без S3 он был не нужен
    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    return pd.read_csv(response["Body"])


def prepare_data(df):
    # убираю строки без цены, нулевые цены и выбросы дороже max_price
    data = df.dropna(subset=[target])
    data = data[(data[target] > 0) & (data[target] <= max_price)]
    return data.reset_index(drop=True)


def split_data(data, test_size=0.2):
    # делю по объявлениям: один listing_id целиком либо в train, либо в test
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(data, groups=data["listing_id"]))
    train_part, test_part = data.iloc[train_idx], data.iloc[test_idx]
    return (
        train_part[features],
        test_part[features],
        train_part[target],
        test_part[target],
    )


def build_pipeline(alpha=0.0, min_frequency=10):
    # тот же pipeline, что в 02_pipeline
    # alpha=0 это обычная линейная регрессия, alpha>0 это Ridge (для экспериментов в mlflow)
    # min_frequency: категории реже этого числа склеиваются в одну
    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist", min_frequency=min_frequency
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Ridge(alpha=alpha) if alpha > 0 else LinearRegression()
    regressor = TransformedTargetRegressor(
        regressor=model,
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


def evaluate(pipeline, X, y):
    pred = pipeline.predict(X)
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": root_mean_squared_error(y, pred),
        "r2": r2_score(y, pred),
    }


def save_pipeline(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)


def load_pipeline(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():

    parser = argparse.ArgumentParser(description="обучить модель цены на данных из S3")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    df = read_s3_csv()
    print("прочитал из S3:", df.shape)

    data = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(data)
    print("train:", len(X_train), "test:", len(X_test))

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    print(
        f"метрики на test: MAE={metrics['mae']:.2f} "
        f"RMSE={metrics['rmse']:.2f} R2={metrics['r2']:.3f}"
    )

    model_path = Path(args.output_dir) / "model.pkl"
    save_pipeline(pipeline, model_path)
    print("модель сохранена:", model_path)


if __name__ == "__main__":
    main()
