# Модуль 1 — Titanic: EDA и бинарная классификация

**Автор:** Архипов Кирилл Владимирович, АСОиУбз-23-2  
**Дата выполнения:** 03.12.2026  
**Отчёт:** [notebook.ipynb](./notebook.ipynb)

## Результаты на отложенной выборке

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8489 |
| Decision Tree | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 |
| Random Forest | 0.7989 | 0.8000 | 0.6377 | 0.7097 | 0.8436 |

Время обучения LR — 0.00867 с; DT — 0.00263 с; RF — 0.20007 с. Использовано стратифицированное разбиение 80/20 с random_state=42. Лучший ROC-AUC у LR.

## Запуск (Python 3.13)

Из папки `module-1-titanic`:

```bash
python -m pip install -r requirements.txt
python -m notebook
```

Открыть `notebook.ipynb`, выбрать Python 3, выполнить Run All. Графики и результаты уже сохранены в ноутбуке. После публикации в ветке main запустить раздел 11; источник должен быть GitHub Raw, все проверки — True. До публикации работает локальная проверка. Если используется другой Python, рекомендуется создать отдельное окружение с указанными версиями библиотек.

## Быстрая загрузка из GitHub после публикации

```python
import joblib
import requests
from io import BytesIO
BASE_URL = 'https://raw.githubusercontent.com/Nelond-prog/ml-course-arhipov/main/module-1-titanic'
response = requests.get(f'{BASE_URL}/models/lr_model.pkl', timeout=10)
response.raise_for_status()
model = joblib.load(BytesIO(response.content))
```

Для применения также нужны `scaler.pkl`, `le_sex.pkl`, `feature_cols.json` и функция `predict_passenger()` из раздела 9. Загружать pickle-файлы только из доверенного репозитория.

## Структура

- `notebook.ipynb` — полный отчёт из 14 разделов;
- `data/` — исходные train/test и описание;
- `models/` — обученные модели, трансформеры и метаданные;
- `examples/` — графики EDA, ROC, матрицы ошибок, важность признаков;
- `requirements.txt` — зависимости;
- `full_code.py` — полный код с комментариями (формат Jupytext).

Источник: [Kaggle Titanic](https://www.kaggle.com/c/titanic). При подготовке использовался ChatGPT, результаты получены выполнением кода.
