import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from features import CATEGORICAL, FEATURES, TARGET, prediction_features


@st.cache_resource
def load_model():
    with Path(__file__).with_name("model.pickle").open("rb") as file:
        return pickle.load(file)


def show_predictions(bundle):
    st.subheader("Загрузите CSV с характеристиками автомобилей")
    st.write("Пустые поля заполняются по тренировочной выборке. Цена для прогноза не нужна.")
    st.download_button(
        "Скачать пример CSV",
        pd.DataFrame([bundle["example"]], columns=FEATURES).to_csv(index=False),
        file_name="cars_example.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("CSV с разделителем-запятой", type="csv")
    if uploaded is None:
        return

    model = bundle["pipeline"]
    try:
        cars = pd.read_csv(uploaded, encoding="utf-8-sig")
        features = prediction_features(cars)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Проверьте CSV. {error}")
        return

    preprocess = model.named_steps["preprocess"]
    unknown_columns = [
        column
        for branch, columns in (("seats", ["seats"]), ("category", CATEGORICAL))
        for column, categories in zip(
            columns, preprocess.named_transformers_[branch]["onehot"].categories_, strict=True
        )
        if (features[column].notna() & ~features[column].isin(categories)).any()
    ]
    if unknown_columns:
        st.warning(
            f"Новые категории в столбцах {', '.join(unknown_columns)} "
            "кодируются так же, как базовые."
        )
    predictions = model.predict(features)
    output = cars.assign(predicted_selling_price=predictions.round(2))
    if (predictions < 0).any():
        st.warning("Некоторые прогнозы отрицательны. Проверьте характеристики этих автомобилей.")
    st.dataframe(output, hide_index=True)
    st.download_button(
        "Скачать прогнозы",
        output.to_csv(index=False),
        file_name="car_price_predictions.csv",
        mime="text/csv",
    )


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
    st.title("Оценка стоимости автомобиля")

    try:
        bundle = load_model()
    except FileNotFoundError:
        st.error("Файл model.pickle отсутствует. Запустите ноутбук до конца, чтобы обучить модель.")
        return

    prediction_tab, data_tab, weights_tab = st.tabs(["Прогноз", "Распределения", "Коэффициенты"])
    with prediction_tab:
        show_predictions(bundle)

    with data_tab:
        st.subheader("Распределения в тренировочной выборке")
        st.caption("Значения выше 99-го перцентиля исключены из каждого графика.")
        labels = {
            TARGET: "Цена продажи, ₹",
            "km_driven": "Пробег, км",
            "max_power": "Мощность, л. с.",
            "year": "Год выпуска",
        }
        columns = st.columns(2)
        for position, (feature, histogram) in enumerate(bundle["histograms"].items()):
            with columns[position % 2]:
                st.markdown(f"**{labels[feature]}**")
                st.bar_chart(pd.Series(histogram["count"], index=histogram["left"], name="Авто"),
                             x_label=labels[feature], y_label="Количество автомобилей")

    with weights_tab:
        st.subheader("Веса Ridge-регрессии")
        st.caption(
            "Числовые признаки измеряются в стандартных отклонениях от среднего train. "
            "Категориальные веса показывают разницу с опущенной базовой категорией."
        )
        model = bundle["pipeline"]
        names = model.named_steps["preprocess"].get_feature_names_out()
        names = [name.split("__", maxsplit=1)[-1] for name in names]
        weights = pd.Series(
            model.named_steps["regressor"].coef_, index=names, name="Коэффициент, ₹"
        ).sort_values()
        st.bar_chart(weights, horizontal=True, sort=False, color="#176D7B")
        st.dataframe(weights.to_frame())


if __name__ == "__main__":
    main()
