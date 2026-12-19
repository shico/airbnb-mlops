"""
streamlit приложение для анализа предсказаний модели цены

запуск из корня проекта python -m streamlit run app.py

"""

from pathlib import Path

import pandas as pd
import streamlit as st

EXAMPLES = Path(__file__).parent / "examples"
#делаю одинаковые интервалы цены для обеих выборок
BINS = [0, 50, 100, 150, 200, 300, 400, 600, 1000, 3000]

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний цены Airbnb")
st.caption("Offline-анализ готовых CSV с предсказаниями, не production-мониторинг")


@st.cache_data
def load_example(name):
    return pd.read_csv(EXAMPLES / name)


def load_csv(uploaded, example_name):
    #если файл не выбран, берем пример из examples/, поэтому приложение сразу работает
    try:
        df = pd.read_csv(uploaded) if uploaded is not None else load_example(example_name)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Не удалось прочитать CSV: {error}")
        st.stop()
    if df.empty:
        st.warning("В таблице нет строк")
        st.stop()
    if "prediction" not in df.columns:
        st.error("В CSV нет столбца prediction")
        st.stop()
    return df


def shares(series):
    #доли вместо абсолютных чисел, чтобы сравнивать выборки разного размера
    result = pd.cut(series, BINS).value_counts(normalize=True, sort=False)
    result.index = result.index.astype(str)
    return result


new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type=["csv"])
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type=["csv"])
new = load_csv(new_file, "predictions_new.csv")
base = load_csv(base_file, "predictions_base.csv")

#фильтр по типу комнаты
if "room_type" in new.columns:
    types = sorted(new["room_type"].dropna().unique().tolist())
    selected = st.sidebar.multiselect("Тип комнаты", types, default=types)
    new = new[new["room_type"].isin(selected)]
    base = base[base["room_type"].isin(selected)] if "room_type" in base.columns else base
    if new.empty:
        st.warning("Выберите хотя бы один тип комнаты")
        st.stop()

st.header("Новая выборка")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Объекты", len(new))
c2.metric("Средняя цена", f"{new['prediction'].mean():.1f}")
c3.metric("Медиана", f"{new['prediction'].median():.1f}")
c4.metric("Стд", f"{new['prediction'].std():.1f}")

left, right = st.columns(2)
with left:
    st.subheader("Распределение предсказаний")
    #sort=False, чтобы интервалы шли по возрастанию цены
    st.bar_chart(shares(new["prediction"]), sort=False)
with right:
    st.subheader("Статистики")
    st.dataframe(new["prediction"].describe())

#если в файле есть настоящая цена, считаем качество
if "price" in new.columns:
    st.subheader("Качество предсказаний")
    error = new["prediction"] - new["price"]
    c1, c2 = st.columns(2)
    c1.metric("MAE", f"{error.abs().mean():.1f}")
    c2.metric("RMSE", f"{(error**2).mean() ** 0.5:.1f}")
    st.scatter_chart(new, x="price", y="prediction")

st.header("Сравнение с базовой выборкой")
c1, c2, c3 = st.columns(3)
c1.metric("Base: среднее", f"{base['prediction'].mean():.1f}")
c2.metric(
    "New: среднее",
    f"{new['prediction'].mean():.1f}",
    f"{new['prediction'].mean() - base['prediction'].mean():+.1f}",
)
c3.metric("Объекты base / new", f"{len(base)} / {len(new)}")

hist = pd.DataFrame({"Base": shares(base["prediction"]), "New": shares(new["prediction"])})
st.bar_chart(hist, stack=False, sort=False)


with st.expander("Первые строки новой выборки"):
    st.dataframe(new.head(50))
