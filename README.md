# Цена автомобиля

Регрессия для предсказания `selling_price` по характеристикам подержанной машины. Ноутбук с экспериментом, обученная модель и приложение Streamlit.

## Запуск приложения

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Для ноутбука дополнительно: `pip install -r requirements-notebook.txt`. Эти пакеты не нужны приложению и не ставятся на Streamlit Cloud: `ydata-profiling` тянет `numba`, а он не собирается на Python 3.14.

Модель и параметры предобработки лежат в `model.pickle`. Исходные таблицы и выборка для графиков — в `data/`.

## Состав

- `HW1_Regression_with_inference_base.ipynb` — EDA, обучение и сравнение моделей
- `model.pickle` — Ridge, scaler, One-Hot-кодировщик и медианы для пропусков
- `app.py` — графики, прогноз по форме или CSV, веса модели
- `conclusions.md` — выводы, метрики и оценка приложения

Ссылку на Streamlit Community Cloud нужно добавить в `conclusions.md` после публикации.
