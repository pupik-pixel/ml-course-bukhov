# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Бухов Евгений Сергеевич, АСОиУБз-23-2  
**Дата обучения:** 2026-11-29  
**Дисциплина:** Машинное обучение (продвинутый уровень)

## 🎯 Задача

Бинарная классификация: предсказать выживание пассажира «Титаника»
(0 — погиб, 1 — выжил). Основная метрика — ROC-AUC (классы
несбалансированы 62/38, accuracy завышает качество).

## 📊 Результаты

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|--------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.8101 | 0.7966 | 0.6812 | 0.7344 | 0.8549 |
| Decision Tree | 0.8324 | 0.8000 | 0.7536 | 0.7761 | 0.8402 |
| Random Forest | 0.8212 | 0.8136 | 0.6957 | 0.7500 | **0.8551** |
| Random Forest (tuned) | 0.8212 | 0.8246 | 0.6812 | 0.7460 | 0.8510 |

> Точные значения — в [`models/metrics.json`](./models/metrics.json).

## 📁 Структура

```
module-1-titanic/
├── notebook.ipynb      # полный отчёт (14 разделов)
├── README.md
├── requirements.txt
├── data/               # train.csv, test.csv, titanic_info.md
├── models/             # .pkl, feature_cols.json, metrics.json
└── examples/           # графики EDA, ROC, матрицы ошибок
```

## 🚀 Быстрый старт

```python
import joblib, requests, json
from io import BytesIO

BASE_URL = ("https://raw.githubusercontent.com/pupik-pixel/"
            "ml-course-bukhov/main/module-1-titanic")
model = joblib.load(BytesIO(
    requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(
    requests.get(f"{BASE_URL}/models/scaler.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

Пайплайн предобработки и функция `predict_passenger` — в
`notebook.ipynb`, раздел 9.
