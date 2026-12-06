"""обучение модели для docker

делает то же, что notebooks/02_pipeline.ipynb, только без jupyter
читает csv из S3, обучает pipeline, считает метрики и сохраняет model.pkl
"""

import argparse
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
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
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    return pd.read_csv(response["Body"])


def build_pipeline():
    # тот же pipeline, что в 02_pipeline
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
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    regressor = TransformedTargetRegressor(
        regressor=LinearRegression(),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


def main():

    parser = argparse.ArgumentParser(description="обучить модель цены на данных из S3")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    df = read_s3_csv()
    print("прочитал из S3:", df.shape)

    data = df[(df[target] > 0) & (df[target] <= max_price)]

    # делю по объявлениям, как в тетрадках: один listing_id целиком либо в train, либо в test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_idx, test_idx = next(splitter.split(data, groups=data["listing_id"]))
    train_part, test_part = data.iloc[train_idx], data.iloc[test_idx]
    X_train, y_train = train_part[features], train_part[target]
    X_test, y_test = test_part[features], test_part[target]
    print("train:", len(X_train), "test:", len(X_test))

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    print(
        f"метрики на test: MAE={mean_absolute_error(y_test, pred):.2f} "
        f"RMSE={root_mean_squared_error(y_test, pred):.2f} R2={r2_score(y_test, pred):.3f}"
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    print("модель сохранена:", output / "model.pkl")


if __name__ == "__main__":
    main()
