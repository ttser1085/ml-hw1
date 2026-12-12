import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pickle"
EDA_PATH = ROOT / "data" / "train_eda.csv"

st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_artifact():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return pd.read_csv(EDA_PATH)


def strip_units(series):
    number = series.astype("string").str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(number, errors="coerce")


def prepare_features(frame, artifact):
    data = frame.copy()
    missing = [col for col in artifact["num_cols"] + artifact["cat_cols"] if col not in data.columns]
    if missing:
        raise ValueError("В данных нет столбцов: " + ", ".join(missing))

    for col in ("mileage", "engine", "max_power"):
        if not pd.api.types.is_numeric_dtype(data[col]):
            data[col] = strip_units(data[col])
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(artifact["medians"][col])

    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["km_driven"] = pd.to_numeric(data["km_driven"], errors="coerce")
    if data[["year", "km_driven"]].isna().any().any():
        raise ValueError("В столбцах year и km_driven должны быть числа.")

    data["seats"] = pd.to_numeric(data["seats"], errors="coerce").fillna(artifact["medians"]["seats"])
    data["seats"] = data["seats"].round().astype(int)

    encoded = pd.DataFrame(
        artifact["encoder"].transform(data[artifact["cat_cols"]]),
        columns=artifact["encoder"].get_feature_names_out(artifact["cat_cols"]),
        index=data.index,
    )
    matrix = pd.concat([data[artifact["num_cols"]], encoded], axis=1)
    matrix = matrix[artifact["feature_names"]]
    return artifact["scaler"].transform(matrix)


def predict(frame, artifact):
    return artifact["model"].predict(prepare_features(frame, artifact))


def histogram(data, column, title, xlabel):
    upper = data[column].quantile(0.99)
    shown = data[data[column] <= upper]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.histplot(shown[column], bins=30, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Число машин")
    fig.tight_layout()
    return fig


def boxplot(data, column):
    order = data.groupby(column)["selling_price"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.boxplot(data=data, x=column, y="selling_price", order=order, showfliers=False, ax=ax)
    ax.set_ylabel("Цена")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


artifact = load_artifact()
eda = load_eda()

st.title("Прогноз цены автомобиля")
st.caption("Ridge-регрессия, alpha = 1000, признаки после One-Hot и стандартизации.")

overview, forecast, weights = st.tabs(["Данные", "Прогноз", "Коэффициенты"])

with overview:
    st.subheader("Как устроена цена в обучающей выборке")
    st.write(
        "Графики построены по train после удаления дубликатов и приведения пробега, "
        "объёма двигателя и мощности к числам. У цены и пробега на гистограммах скрыт "
        "крайний 1% значений, иначе несколько очень дорогих и очень поезженных машин сжимают шкалу."
    )
    left, right = st.columns(2)
    with left:
        st.pyplot(histogram(eda, "selling_price", "Распределение цены", "Цена"))
        st.pyplot(histogram(eda, "year", "Год выпуска", "Год"))
    with right:
        st.pyplot(histogram(eda, "km_driven", "Пробег", "Км"))
        st.pyplot(histogram(eda, "max_power", "Мощность", "л.с."))

    left, right = st.columns(2)
    with left:
        st.pyplot(boxplot(eda, "transmission"))
        st.caption("Автомат в типичной цене заметно дороже механики.")
    with right:
        st.pyplot(boxplot(eda, "fuel"))
        st.caption("Дизель дороже бензина, LPG самый дешёвый.")

with forecast:
    st.subheader("Оценка одной машины или файла")
    mode = st.radio("Как передать признаки", ["Форма", "CSV-файл"], horizontal=True)
    categories = artifact["categories"]

    if mode == "Форма":
        with st.form("car"):
            col1, col2, col3 = st.columns(3)
            year = col1.number_input("Год выпуска", min_value=1980, max_value=2025, value=2015)
            km_driven = col2.number_input("Пробег, км", min_value=0, value=50000, step=1000)
            mileage = col3.number_input("Расход, км/л", min_value=0.0, value=20.0, step=0.1)
            engine = col1.number_input("Объём двигателя, см³", min_value=0, value=1248, step=1)
            max_power = col2.number_input("Мощность, л.с.", min_value=0.0, value=82.0, step=0.1)
            seats = col3.selectbox("Мест", categories["seats"], index=categories["seats"].index(5))
            fuel = col1.selectbox("Топливо", categories["fuel"], index=categories["fuel"].index("Diesel"))
            seller_type = col2.selectbox("Продавец", categories["seller_type"])
            transmission = col3.selectbox("Коробка", categories["transmission"])
            owner = col1.selectbox("Владелец", categories["owner"])
            submitted = st.form_submit_button("Оценить")
        if submitted:
            row = pd.DataFrame(
                [
                    {
                        "year": year,
                        "km_driven": km_driven,
                        "mileage": mileage,
                        "engine": engine,
                        "max_power": max_power,
                        "seats": seats,
                        "fuel": fuel,
                        "seller_type": seller_type,
                        "transmission": transmission,
                        "owner": owner,
                    }
                ]
            )
            try:
                price = float(predict(row, artifact)[0])
            except ValueError as error:
                st.error("Не получилось посчитать цену. Проверьте, что категории и числа из обучающей выборки. " + str(error))
            else:
                st.metric("Прогноз цены", f"{price:,.0f} ₽".replace(",", " "))
    else:
        st.write(
            "Нужны столбцы year, km_driven, mileage, engine, max_power, seats, "
            "fuel, seller_type, transmission, owner. "
            "mileage, engine и max_power можно передать числами или строками с единицами, как в исходных данных."
        )
        uploaded = st.file_uploader("CSV с признаками", type="csv")
        if uploaded is not None:
            table = pd.read_csv(uploaded)
            try:
                table = table.copy()
                table["predicted_price"] = predict(table, artifact)
            except ValueError as error:
                st.error("Не получилось посчитать цену. Проверьте столбцы и категории. " + str(error))
            else:
                st.dataframe(table, use_container_width=True)
                st.download_button(
                    "Скачать прогноз",
                    table.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )

with weights:
    st.subheader("Веса Ridge после стандартизации")
    st.write(
        "Коэффициент показывает, на сколько рублей меняется прогноз, если признак "
        "вырастает на одно своё стандартное отклонение, а остальные не меняются. "
        "Для категорий опорный уровень не попал в таблицу: его вклад сидит в свободном члене. "
        "Опорные уровни — CNG, Dealer, Automatic, First Owner и 2 места."
    )
    coefficients = pd.Series(artifact["model"].coef_, index=artifact["feature_names"])
    coefficients = coefficients.sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#c44e52" if value < 0 else "#4c72b0" for value in coefficients]
    ax.barh(coefficients.index, coefficients.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент, ₽ на 1 стандартное отклонение")
    fig.tight_layout()
    st.pyplot(fig)
    st.write(f"Свободный член: {artifact['model'].intercept_:,.0f} ₽".replace(",", " "))
