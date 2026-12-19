from unittest.mock import MagicMock, patch
import io

import pytest

from src.train import features, max_price, prepare_data, read_s3_csv, split_data, target


def test_prepare_data_drops_outliers_and_bad_prices(raw_data):
    data = prepare_data(raw_data)
    # 10 объявлений по 2 снимка, 3 плохие строки выкинуты
    assert len(data) == 20
    assert data[target].notna().all()
    assert (data[target] > 0).all()
    assert (data[target] <= max_price).all()


def test_prepare_data_keeps_columns(raw_data):
    data = prepare_data(raw_data)
    assert list(data.columns) == list(raw_data.columns)


def test_split_data_by_listing_id(raw_data):
    data = prepare_data(raw_data)
    X_train, X_test, y_train, y_test = split_data(data, test_size=0.3)

    assert list(X_train.columns) == features
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == len(data)
    # главное требование из дз1, чтобы одно объявление не попадает и в train, и в test
    train_ids = set(data.loc[X_train.index, "listing_id"])
    test_ids = set(data.loc[X_test.index, "listing_id"])
    assert train_ids.isdisjoint(test_ids)


def test_split_data_is_reproducible(raw_data):
    data = prepare_data(raw_data)
    first = split_data(data, test_size=0.3)[1].index.tolist()
    second = split_data(data, test_size=0.3)[1].index.tolist()
    assert first == second


def test_read_s3_csv_with_mock(raw_data, monkeypatch):
    # настоящий s3 не трогаю, а подменяю boto3.client на mock, который отдает маленький csv
    for key, value in {
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "prepared/listings.csv",
    }.items():
        monkeypatch.setenv(key, value)

    body = io.BytesIO(raw_data.to_csv(index=False).encode())
    fake_s3 = MagicMock()
    fake_s3.get_object.return_value = {"Body": body}
    fake_boto3 = MagicMock()
    fake_boto3.client.return_value = fake_s3

    with patch.dict("sys.modules", {"boto3": fake_boto3}):
        df = read_s3_csv()

    fake_s3.get_object.assert_called_once_with(
        Bucket="test-bucket", Key="prepared/listings.csv"
    )
    assert df.shape == raw_data.shape


def test_read_s3_csv_without_keys(monkeypatch):
    for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="заполните .env"):
        read_s3_csv()
