import pickle
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Пробег на единицу топлива",
    "engine": "Объём двигателя, см³",
    "max_power": "Мощность, bhp",
    "seats": "Число мест",
    "fuel": "Топливо",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Владение",
    "selling_price": "Цена",
}
VALUES = {
    "Diesel": "Дизель",
    "Petrol": "Бензин",
    "CNG": "Метан (CNG)",
    "LPG": "Пропан-бутан (LPG)",
    "Dealer": "Дилер",
    "Individual": "Частное лицо",
    "Trustmark Dealer": "Сертифицированный дилер",
    "Automatic": "Автоматическая",
    "Manual": "Механическая",
    "First Owner": "Первый владелец",
    "Second Owner": "Второй владелец",
    "Third Owner": "Третий владелец",
    "Fourth & Above Owner": "Четвёртый и последующие",
    "Test Drive Car": "Автомобиль для тест-драйва",
}
COLORS = ["#2563eb", "#0d9488", "#d97706", "#9333ea"]


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "eda_train.csv")


def format_number(value):
    return f"{value:,.0f}".replace(",", " ")


def categories(model):
    encoder = model.named_steps["preprocessor"].named_transformers_["categorical"]
    return dict(zip(encoder.feature_names_in_, encoder.categories_))


def predict_frame(frame, model):
    missing = [column for column in model.feature_names_in_ if column not in frame.columns]
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("В CSV нет строк с автомобилями.")
    predictions = model.predict(frame)
    if not np.isfinite(predictions).all():
        raise ValueError("Получены нечисловые прогнозы. Проверьте значения признаков.")
    result = frame.copy()
    result["predicted_price"] = predictions
    return result


def read_csv(content, separator):
    try:
        return pd.read_csv(BytesIO(content), sep=separator, encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Сохраните CSV в кодировке UTF-8.") from error
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError("Не удалось прочитать CSV. Проверьте разделитель и структуру файла.") from error


def show_chart(figure, height=440):
    figure.update_layout(
        height=height,
        margin={"l": 20, "r": 25, "t": 35, "b": 35},
        font={"size": 14},
        legend_title_text="",
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def manual_prediction(model, data):
    options = categories(model)
    defaults = data.mode().iloc[0]
    st.caption("Укажи характеристики одного автомобиля и нажми «Рассчитать цену».")
    with st.form("car_features"):
        left, right = st.columns(2, gap="large")
        with left:
            year = st.number_input(
                LABELS["year"], min_value=1900, max_value=date.today().year,
                value=int(data["year"].median()), key="year",
            )
            km_driven = st.number_input(
                LABELS["km_driven"], min_value=0, value=int(data["km_driven"].median()),
                step=1000, key="km_driven",
            )
            engine = st.number_input(
                LABELS["engine"], min_value=1, value=int(data["engine"].median()),
                step=50, key="engine",
            )
            max_power = st.number_input(
                LABELS["max_power"], min_value=0.1, value=float(data["max_power"].median()),
                step=1.0, key="max_power",
            )
            mileage = st.number_input(
                LABELS["mileage"], min_value=0.0, value=float(data["mileage"].median()),
                step=0.1, help="Бензин и дизель — км/л; CNG и LPG — км/кг.", key="mileage",
            )
        with right:
            selected = {}
            for column in ["fuel", "seller_type", "transmission", "owner", "seats"]:
                values = options[column].tolist()
                selected[column] = st.selectbox(
                    LABELS[column], values, index=values.index(defaults[column]),
                    format_func=lambda value: VALUES.get(value, str(value)), key=column,
                )
        submitted = st.form_submit_button("Рассчитать цену", type="primary", width="stretch")
    if submitted:
        frame = pd.DataFrame([{
            "year": year, "km_driven": km_driven, "engine": engine,
            "max_power": max_power, "mileage": mileage, **selected,
        }])
        prediction = predict_frame(frame, model)["predicted_price"].iloc[0]
        with st.container(border=True):
            st.metric("Прогноз цены", format_number(prediction))
            st.caption("Цена в единицах исходного датасета; это оценка модели по введённым признакам.")
        if prediction < 0:
            st.warning("Модель выдала отрицательную цену. Для этого набора признаков оценка непригодна.")
        if year < data["year"].min() or year > data["year"].max():
            st.warning("Этот год выпуска выходит за диапазон обучающей выборки: 1983–2020.")


def csv_prediction(model, data):
    st.caption("Одна строка — один автомобиль. Названия столбцов должны совпадать с шаблоном.")
    template = data.loc[[0], model.feature_names_in_]
    st.download_button(
        "Скачать шаблон CSV", template.to_csv(index=False).encode("utf-8-sig"),
        file_name="cars_template.csv", mime="text/csv", on_click="ignore",
    )
    with st.expander("Формат входных данных"):
        st.write(
            "Обязательные столбцы: " + ", ".join(f"`{name}`" for name in model.feature_names_in_) + "."
        )
        st.write(
            "Пустые ячейки допустимы. В mileage, engine и max_power можно оставить единицы "
            "kmpl, km/kg, CC и bhp. Дополнительные столбцы сохраняются в результате."
        )
        st.write("Категории в CSV записываются по-английски:")
        for column, values in categories(model).items():
            st.caption(f"{column}: " + ", ".join(map(str, values)))
    separator = st.selectbox("Разделитель CSV", [",", ";", "\t"],
                             format_func=lambda value: {",": "Запятая", ";": "Точка с запятой", "\t": "Табуляция"}[value])
    uploaded = st.file_uploader("CSV с автомобилями", type="csv", max_upload_size=10)
    if uploaded is None:
        return
    try:
        frame = read_csv(uploaded.getvalue(), separator)
        result = predict_frame(frame, model)
    except (ValueError, TypeError, OverflowError) as error:
        st.error(f"Не удалось получить прогноз: {error}")
        return
    for column, known in categories(model).items():
        unknown = frame[column].dropna()[~frame[column].dropna().isin(known)].unique()
        if len(unknown):
            st.warning(f"Незнакомые значения в {column}: {', '.join(map(str, unknown[:5]))}. "
                       "Модель не обучалась на этих категориях; их индикаторы будут нулевыми.")
    if (result["predicted_price"] < 0).any():
        st.warning("Есть отрицательные прогнозы цены. Для таких строк оценка модели непригодна.")
    st.success(f"Готово: прогноз для {format_number(len(result))} автомобилей.")
    st.dataframe(result, hide_index=True, width="stretch")
    st.download_button(
        "Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
        file_name="car_predictions.csv", mime="text/csv", on_click="ignore", type="primary",
    )


def show_eda(data):
    st.subheader("Обучающая выборка")
    st.caption("Данные после удаления повторов и заполнения пропусков, как в ноутбуке. Фильтры меняют только графики.")
    first, second = st.columns(2)
    fuel = first.multiselect("Топливо в EDA", data["fuel"].unique().tolist(), format_func=lambda value: VALUES[value])
    years = second.slider("Годы выпуска в EDA", int(data["year"].min()), int(data["year"].max()),
                          (int(data["year"].min()), int(data["year"].max())))
    filtered = data[data["year"].between(*years)]
    if fuel:
        filtered = filtered[filtered["fuel"].isin(fuel)]
    if filtered.empty:
        st.info("По выбранным фильтрам автомобилей нет. Измени топливо или годы выпуска.")
        return
    first, second, third = st.columns(3)
    first.metric("Автомобилей", format_number(len(filtered)))
    second.metric("Медианная цена", format_number(filtered["selling_price"].median()))
    third.metric("Медианный пробег, км", format_number(filtered["km_driven"].median()))
    st.subheader("Распределение цен")
    log_price = st.toggle("Логарифмическая шкала цены", value=True)
    prices = np.log10(filtered["selling_price"]) if log_price else filtered["selling_price"]
    counts, edges = np.histogram(prices, bins=40)
    centers = (edges[:-1] + edges[1:]) / 2
    if log_price:
        centers, widths = 10 ** centers, np.diff(10 ** edges)
    else:
        widths = np.diff(edges)
    histogram = px.bar(x=centers, y=counts, labels={"x": "Цена", "y": "Число автомобилей"},
                       color_discrete_sequence=COLORS)
    histogram.update_traces(width=widths, hovertemplate="Цена: %{x:,.0f}<br>Автомобилей: %{y}<extra></extra>")
    histogram.update_xaxes(type="log" if log_price else "linear")
    show_chart(histogram)
    st.subheader("Связь характеристик с ценой")
    feature = st.selectbox("Признак по горизонтали", ["max_power", "engine", "year", "km_driven"],
                           format_func=lambda value: LABELS[value])
    chart_data = filtered.assign(Топливо=filtered["fuel"].map(VALUES))
    scatter = px.scatter(
        chart_data, x=feature, y="selling_price", color="Топливо", opacity=0.45,
        labels=LABELS, log_y=log_price, color_discrete_sequence=COLORS,
        hover_data={"year": True, "km_driven": ":,.0f", "selling_price": ":,.0f"},
        render_mode="svg",
    )
    show_chart(scatter, height=480)
    st.caption("Каждая точка — строка обучающей выборки. Наведение показывает значения; выделение области увеличивает график.")
    st.subheader("Цена и коробка передач")
    box_data = filtered.assign(Коробка=filtered["transmission"].map(VALUES))
    box = px.box(box_data, x="Коробка", y="selling_price", color="Коробка", log_y=log_price,
                 labels=LABELS, color_discrete_sequence=COLORS, points="outliers")
    box.update_layout(showlegend=False)
    show_chart(box)
    st.caption("Линия внутри прямоугольника — медиана; прямоугольник охватывает средние 50% цен. Точки показывают выбросы.")


def coefficient_label(name, model):
    if name in LABELS:
        return LABELS[name]
    for column in categories(model):
        if name.startswith(column + "_"):
            value = name[len(column) + 1:]
            return f"{LABELS[column]}: {VALUES.get(value, value)}"
    return name


def show_coefficients(model):
    st.subheader("Коэффициенты Ridge")
    coefficients = pd.DataFrame({
        "feature": model[:-1].get_feature_names_out(),
        "coefficient": model.named_steps["model"].coef_,
    })
    numeric = model.named_steps["preprocessor"].transformers_[0][2]
    group = st.radio("Группа признаков", ["Числовые", "Категориальные"], horizontal=True)
    mask = coefficients["feature"].isin(numeric)
    selected = coefficients[mask if group == "Числовые" else ~mask].copy()
    selected["label"] = selected["feature"].map(lambda value: coefficient_label(value, model))
    selected = selected.sort_values("coefficient")
    figure = px.bar(
        selected, x="coefficient", y="label", orientation="h",
        color=np.where(selected["coefficient"] >= 0, "Положительный", "Отрицательный"),
        color_discrete_map={"Положительный": COLORS[0], "Отрицательный": "#dc6847"},
        labels={"coefficient": "Коэффициент, в единицах цены", "label": ""},
    )
    figure.update_yaxes(categoryorder="array", categoryarray=selected["label"].tolist())
    figure.update_traces(hovertemplate="%{y}<br>Коэффициент: %{x:,.0f}<extra></extra>")
    show_chart(figure, max(400, len(selected) * 38 + 100))
    if group == "Числовые":
        st.write("Коэффициент показывает изменение прогноза при увеличении признака на одно стандартное "
                 "отклонение train и неизменных остальных признаках. Число мест закодировано как категория.")
    else:
        st.write("Коэффициент показывает разницу прогноза относительно базовой категории при неизменных остальных признаках.")
        encoder = model.named_steps["preprocessor"].named_transformers_["categorical"]
        baselines = [f"{LABELS[column]} — {VALUES.get(str(values[index]), str(values[index]))}"
                     for column, values, index in zip(encoder.feature_names_in_, encoder.categories_, encoder.drop_idx_)]
        st.caption("Базовые категории: " + "; ".join(baselines) + ".")
    st.caption("Это зависимости внутри обученной модели; они не доказывают причинного влияния на рыночную цену.")


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚘", layout="wide")
    st.title("Оценка стоимости автомобиля")
    st.caption("Прогноз по характеристикам · исследование данных · коэффициенты модели")
    try:
        model, data = load_model(), load_data()
    except (OSError, ImportError, ValueError, pickle.UnpicklingError) as error:
        st.error(f"Не удалось загрузить модель или данные приложения: {error}")
        st.stop()
    prediction_tab, eda_tab, coefficients_tab = st.tabs(["Прогноз цены", "Исследование данных", "Коэффициенты модели"])
    with prediction_tab:
        method = st.radio("Способ ввода", ["Один автомобиль", "Загрузка CSV"], horizontal=True)
        if method == "Один автомобиль":
            manual_prediction(model, data)
        else:
            csv_prediction(model, data)
        st.caption("Обучающая выборка содержит автомобили 1983–2020 годов выпуска. "
                   "На test прогноз Ridge оказался в пределах ±10% от реальной цены для 24,9% автомобилей.")
    with eda_tab:
        show_eda(data)
    with coefficients_tab:
        show_coefficients(model)


if __name__ == "__main__":
    main()
