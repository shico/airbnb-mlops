import pandas as pd
import pytest

from src.train import build_pipeline, features, target


@pytest.fixture
def raw_data():
    # маленькая таблица в формате prepared/listings.csv, полный датасет и s3 не нужны
    # у каждого listing_id по 2 снимка, как в настоящих данных
    # строки попросил сгенерировать клод опус 5.5, руками писать это с ума сойдешь

    # пы сы я не знаю почему, но когда я нажимаю сохранить, то все строки всегда становятся столбцами
    # надеюсь все норм
    rows = []
    homes = [
        (
            2,
            1.0,
            1.0,
            1.0,
            2.0,
            "Westminster",
            "Entire rental unit",
            "Entire home/apt",
            250.0,
        ),
        (
            4,
            1.0,
            2.0,
            2.0,
            3.0,
            "Camden",
            "Entire rental unit",
            "Entire home/apt",
            300.0,
        ),
        (
            1,
            1.0,
            1.0,
            1.0,
            1.0,
            "Hackney",
            "Private room in home",
            "Private room",
            70.0,
        ),
        (
            2,
            1.5,
            1.0,
            None,
            2.0,
            "Hackney",
            "Private room in home",
            "Private room",
            90.0,
        ),
        (6, 2.0, 3.0, 4.0, 2.0, "Sutton", "Entire home", "Entire home/apt", 210.0),
        (3, None, 1.0, 2.0, 5.0, "Camden", "Entire home", "Entire home/apt", 180.0),
        (
            1,
            1.0,
            1.0,
            1.0,
            1.0,
            "Westminster",
            "Private room in home",
            "Private room",
            110.0,
        ),
        (
            5,
            2.0,
            2.0,
            3.0,
            2.0,
            "Sutton",
            "Entire rental unit",
            "Entire home/apt",
            190.0,
        ),
        (
            2,
            1.0,
            1.0,
            1.0,
            30.0,
            "Hackney",
            "Entire rental unit",
            "Entire home/apt",
            140.0,
        ),
        (8, 3.0, 4.0, 5.0, 3.0, "Westminster", "Entire home", "Entire home/apt", 600.0),
    ]
    for listing_id, home in enumerate(homes, start=1):
        for snapshot in ["2026-03-21", "2026-06-19"]:
            rows.append((listing_id, snapshot, 51.5, -0.1, *home))
    # строки, которые prepare_data должен выкинуть так как выброс, нулевая цена и пропуск цены
    rows.append(
        (
            11,
            "2026-03-21",
            51.5,
            -0.1,
            2,
            1.0,
            1.0,
            1.0,
            2.0,
            "Camden",
            "Entire rental unit",
            "Entire home/apt",
            5000.0,
        )
    )
    rows.append(
        (
            12,
            "2026-03-21",
            51.5,
            -0.1,
            2,
            1.0,
            1.0,
            1.0,
            2.0,
            "Camden",
            "Entire rental unit",
            "Entire home/apt",
            0.0,
        )
    )
    rows.append(
        (
            13,
            "2026-03-21",
            51.5,
            -0.1,
            2,
            1.0,
            1.0,
            1.0,
            2.0,
            "Camden",
            "Entire rental unit",
            "Entire home/apt",
            None,
        )
    )
    columns = (
        ["listing_id", "snapshot_date", "latitude", "longitude"] + features + [target]
    )
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def train_data(raw_data):
    data = raw_data[(raw_data[target] > 0) & (raw_data[target] <= 2000)]
    return data[features], data[target]


@pytest.fixture
def fitted_pipeline(train_data):
    X, y = train_data
    # min_frequency=1, потому что строк мало и иначе все категории склеятся
    return build_pipeline(min_frequency=1).fit(X, y)


@pytest.fixture
def valid_listing():
    return {
        "accommodates": 6,
        "bathrooms": 2,
        "bedrooms": 2,
        "beds": 4,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Sutton",
        "property_type": "Entire home",
        "room_type": "Entire home/apt",
    }
