"""api для предсказания цены объявления airbnb

при старте загружает готовый pipeline из model.pkl, ничего не обучает
"""

import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


@asynccontextmanager
async def lifespan(app):
    #в docker модель лежит в volume, путь задается в Dockerfile.api
    # путь читаю при старте, а не при импорте, чтобы в тестах можно было подставить свою модель
    model_path = os.getenv("MODEL_PATH", "models/model.pkl")
    with open(model_path, "rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accommodates: int = Field(ge=1)
    #пропуски разрешаю, pipeline сам заполнит их медианой
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    #чтобы быстро проверить, что api живой и модель загружена
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict")
def predict(listing: Listing):
    #pipeline ждет таблицу, поэтому делаю dataframe из одной строки
    features = pd.DataFrame([listing.model_dump()])
    price = float(app.state.model.predict(features)[0])
    return {"price": round(price, 2)}
