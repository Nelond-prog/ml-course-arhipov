# %%
import numpy as np  # Числовые операции
import pandas as pd  # Работа с таблицами
import matplotlib.pyplot as plt  # Построение графиков
import seaborn as sns  # Статистическая визуализация
from IPython.display import display  # Вывод таблиц в Jupyter
from pathlib import Path  # Работа с путями к файлам
sns.set_theme(style='whitegrid')  # Единый стиль графиков
train_df = pd.read_csv('data/train.csv')  # Загрузка обучающих данных
kaggle_test_df = pd.read_csv('data/test.csv')  # Загрузка тестовых данных Kaggle
print(train_df.shape, kaggle_test_df.shape)  # Число строк и столбцов двух таблиц
balance = train_df['Survived'].value_counts().sort_index()  # Количество пассажиров каждого класса
display(pd.DataFrame({'Количество': balance, 'Доля, %': balance / len(train_df) * 100}).round(2))  # Таблица баланса классов

# %%
display(train_df.head())  # Первые пять строк таблицы
train_df.info()  # Типы столбцов и число непустых значений
display(train_df.describe())  # Основные статистики числовых признаков

# %%
missing = train_df.isnull().sum()  # Количество пропусков по столбцам
missing_pct = missing / len(train_df) * 100  # Доля пропущенных значений
missing_table = pd.DataFrame({'Количество': missing, 'Доля, %': missing_pct})  # Таблица пропусков
display(missing_table.round(2))  # Вывод таблицы с округлением
plt.figure(figsize=(9, 3))  # Размер графика
sns.barplot(x=missing_pct[missing_pct > 0].index, y=missing_pct[missing_pct > 0].values, color='steelblue')  # Столбцы с пропусками
plt.title('Пропуски в обучающей выборке')  # Заголовок
plt.xlabel('Признак')  # Подпись оси X
plt.ylabel('Пропуски, %')  # Подпись оси Y
plt.tight_layout()  # Расположение элементов
plt.savefig('examples/missing_values.png', dpi=150)  # Сохранение графика
plt.show()  # Вывод графика

# %%
numeric = train_df.select_dtypes(include='number')  # Выбор числовых столбцов
statistics = pd.DataFrame({'Асимметрия': numeric.skew(), 'Эксцесс': numeric.kurtosis()})  # Расчёт асимметрии и эксцесса
display(statistics.round(3))  # Вывод статистик
print(train_df['Pclass'].value_counts().sort_index())  # Число пассажиров по классам
print(train_df['Sex'].value_counts())  # Число пассажиров по полу
print(train_df['Embarked'].value_counts())  # Число пассажиров по портам

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 10))  # Создание сетки из шести графиков
# График 1 — распределение целевой переменной
sns.countplot(data=train_df, x='Survived', color='steelblue', ax=axes[0, 0])  # Число пассажиров в каждом классе
axes[0, 0].set(title='Распределение выживших', xlabel='Выжил (0 — нет, 1 — да)', ylabel='Количество')  # Подписи графика
# График 2 — возраст и выживаемость
sns.histplot(data=train_df, x='Age', hue='Survived', kde=True, ax=axes[0, 1])  # Распределение возраста
axes[0, 1].set(title='Возраст и выживаемость', xlabel='Возраст, лет', ylabel='Количество')  # Подписи графика
# График 3 — возраст по классу и исходу
sns.boxplot(data=train_df, x='Pclass', y='Age', hue='Survived', ax=axes[0, 2])  # Диаграмма размаха
axes[0, 2].set(title='Возраст по классу и исходу', xlabel='Класс билета', ylabel='Возраст, лет')  # Подписи графика
# График 4 — корреляция числовых признаков
sns.heatmap(numeric.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[1, 0])  # Матрица корреляций
axes[1, 0].set(title='Корреляционная матрица', xlabel='Признак', ylabel='Признак')  # Подписи графика
# График 5 — выживаемость по полу
sns.barplot(data=train_df, x='Sex', y='Survived', errorbar=None, color='steelblue', ax=axes[1, 1])  # Средняя доля выживших по полу
axes[1, 1].set(title='Выживаемость по полу', xlabel='Пол', ylabel='Доля выживших', ylim=(0, 1))  # Подписи графика
# График 6 — выживаемость по классу
sns.barplot(data=train_df, x='Pclass', y='Survived', errorbar=None, color='steelblue', ax=axes[1, 2])  # Средняя доля выживших по классу
axes[1, 2].set(title='Выживаемость по классу', xlabel='Класс билета', ylabel='Доля выживших', ylim=(0, 1))  # Подписи графика
plt.tight_layout()  # Устранение наложения подписей
plt.savefig('examples/eda_plots.png', dpi=150)  # Сохранение сетки
plt.show()  # Вывод всех графиков

# %%
plt.figure(figsize=(7, 4))  # Размер дополнительного графика
sns.barplot(data=train_df, x='Embarked', y='Survived', errorbar=None, color='steelblue', order=['C', 'Q', 'S'])  # Выживаемость по портам
plt.title('Выживаемость по порту посадки')  # Заголовок
plt.xlabel('Порт посадки')  # Подпись оси X
plt.ylabel('Доля выживших')  # Подпись оси Y
plt.ylim(0, 1)  # Единая шкала долей
plt.tight_layout()  # Расположение элементов
plt.savefig('examples/embarked.png', dpi=150)  # Сохранение графика
plt.show()  # Вывод графика

# %%
from sklearn.model_selection import train_test_split  # Разбиение выборки
train_part, valid_part = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['Survived'])  # Сохранение баланса классов
age_medians = train_part.groupby(['Pclass', 'Sex'])['Age'].median()  # Медианы возраста по группам
age_default = train_part['Age'].median()  # Общая медиана возраста
embarked_mode = train_part['Embarked'].mode()[0]  # Самый частый порт
fare_median = train_part['Fare'].median()  # Медиана стоимости билета

def fill_missing(df):  # Функция обработки пропусков
    df = df.copy()  # Копирование исходной таблицы
    for pclass, sex in age_medians.index:  # Перебор групп класса и пола
        mask = (df['Pclass'] == pclass) & (df['Sex'] == sex) & df['Age'].isnull()  # Поиск пропусков в группе
        df.loc[mask, 'Age'] = age_medians.loc[(pclass, sex)]  # Заполнение групповой медианой
    df['Age'] = df['Age'].fillna(age_default)  # Заполнение возможных оставшихся пропусков
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)  # Заполнение порта модой
    df['Fare'] = df['Fare'].fillna(fare_median)  # Заполнение стоимости медианой
    df = df.drop(columns=['Cabin'])  # Удаление столбца каюты
    return df  # Возврат обработанной таблицы

train_clean = fill_missing(train_part)  # Обработка обучающей части
valid_clean = fill_missing(valid_part)  # Обработка отложенной части
kaggle_clean = fill_missing(kaggle_test_df)  # Обработка теста Kaggle
print(train_clean.isnull().sum().sum(), valid_clean.isnull().sum().sum(), kaggle_clean.isnull().sum().sum())  # Проверка пропусков

# %%
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Кодировщик и масштабирование
le_sex = LabelEncoder()  # Создание кодировщика пола
le_sex.fit(train_clean['Sex'])  # Определение соответствия категорий на обучающей части
print(dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_))))  # Проверка кодирования пола

def prepare_features(df):  # Единая подготовка признаков для трёх таблиц
    df = df.copy()  # Копирование таблицы
    df['Family_Size'] = df['SibSp'] + df['Parch'] + 1  # Размер семьи с учётом пассажира
    df['Is_Alone'] = (df['Family_Size'] == 1).astype(int)  # Индикатор одиночества
    df['Age_Group'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, np.inf], labels=['Ребёнок', 'Подросток', 'Молодой', 'Взрослый', 'Пожилой'], include_lowest=True)  # Возрастные группы
    df['Sex_Encoded'] = le_sex.transform(df['Sex'])  # Кодирование пола
    df['Embarked'] = pd.Categorical(df['Embarked'], categories=['C', 'Q', 'S'])  # Фиксированный порядок портов
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True, dtype=int)  # One-Hot с базовым портом C
    return df  # Возврат таблицы

train_ready = prepare_features(train_clean)  # Подготовка обучающей части
valid_ready = prepare_features(valid_clean)  # Подготовка отложенной части
kaggle_ready = prepare_features(kaggle_clean)  # Подготовка тестовой части
feature_cols = ['Pclass', 'Sex_Encoded', 'Age', 'SibSp', 'Parch', 'Fare', 'Family_Size', 'Is_Alone', 'Embarked_Q', 'Embarked_S']  # Признаки модели по методичке
display(train_ready[feature_cols + ['Age_Group']].head())  # Пример готовых признаков

# %%
from sklearn.linear_model import LogisticRegression  # Логистическая регрессия
from sklearn.tree import DecisionTreeClassifier  # Дерево решений
from sklearn.ensemble import RandomForestClassifier  # Случайный лес
import time  # Измерение времени обучения
X_train = train_ready[feature_cols]  # Признаки обучающей части
y_train = train_ready['Survived']  # Ответы обучающей части
X_test = valid_ready[feature_cols]  # Признаки отложенной части
y_test = valid_ready['Survived']  # Ответы отложенной части
scaler = StandardScaler()  # Создание масштабировщика
X_train_scaled = scaler.fit_transform(X_train)  # Настройка и преобразование обучающих данных
X_test_scaled = scaler.transform(X_test)  # Преобразование отложенных данных без повторной настройки
print(X_train.shape, X_test.shape)  # Размеры выборок

# %%
lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)  # LR с L2-регуляризацией по умолчанию
start = time.perf_counter()  # Начало измерения
lr_model.fit(X_train_scaled, y_train)  # Обучение LR
lr_time = time.perf_counter() - start  # Время обучения LR

dt_model = DecisionTreeClassifier(max_depth=5, min_samples_split=5, min_samples_leaf=2, random_state=42)  # Ограниченное дерево
start = time.perf_counter()  # Начало измерения
dt_model.fit(X_train, y_train)  # Обучение дерева без масштабирования
dt_time = time.perf_counter() - start  # Время обучения дерева

rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=42)  # Ансамбль 100 деревьев
start = time.perf_counter()  # Начало измерения
rf_model.fit(X_train, y_train)  # Обучение случайного леса
rf_time = time.perf_counter() - start  # Время обучения леса
model_table = pd.DataFrame({'Модель': ['Logistic Regression', 'Decision Tree', 'Random Forest'], 'Параметры': ['C=1, max_iter=1000', 'max_depth=5, split=5, leaf=2', 'n_estimators=100, max_depth=5, leaf=2'], 'Масштабирование': ['Да', 'Нет', 'Нет'], 'Время, с': [lr_time, dt_time, rf_time]})  # Сравнение настроек и времени
display(model_table.round(5))  # Вывод таблицы

# %%
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve  # Метрики классификации
models = {'Logistic Regression': lr_model, 'Decision Tree': dt_model, 'Random Forest': rf_model}  # Список моделей
predictions = {}  # Словарь предсказаний классов
probabilities = {}  # Словарь вероятностей
metrics = {}  # Словарь результатов
for name, model in models.items():  # Оценка каждой модели
    X_eval = X_test_scaled if name == 'Logistic Regression' else X_test  # Выбор формата признаков
    X_fit = X_train_scaled if name == 'Logistic Regression' else X_train  # Обучающие признаки для сравнения
    predictions[name] = model.predict(X_eval)  # Предсказанные классы
    probabilities[name] = model.predict_proba(X_eval)[:, 1]  # Вероятности класса 1
    metrics[name] = {'accuracy': accuracy_score(y_test, predictions[name]),  # Доля верных ответов
                     'precision': precision_score(y_test, predictions[name], zero_division=0),  # Точность
                     'recall': recall_score(y_test, predictions[name], zero_division=0),  # Полнота
                     'f1': f1_score(y_test, predictions[name], zero_division=0),  # F1
                     'roc_auc': roc_auc_score(y_test, probabilities[name]),  # Площадь под ROC-кривой
                     'train_accuracy': accuracy_score(y_train, model.predict(X_fit))}  # Accuracy обучения
    print(name)  # Название модели
    print(classification_report(y_test, predictions[name], target_names=['Не выжил', 'Выжил'], zero_division=0))  # Отчёт по классам
metrics['Logistic Regression']['training_time_sec'] = lr_time  # Время LR
metrics['Decision Tree']['training_time_sec'] = dt_time  # Время DT
metrics['Random Forest']['training_time_sec'] = rf_time  # Время RF
metric_table = pd.DataFrame(metrics).T  # Преобразование словаря в таблицу
display(metric_table.round(4))  # Сравнение метрик

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))  # Сетка из трёх матриц
for i, name in enumerate(models):  # Перебор моделей
    cm = confusion_matrix(y_test, predictions[name], labels=[0, 1])  # Подсчёт TN, FP, FN, TP
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Не выжил', 'Выжил'], yticklabels=['Не выжил', 'Выжил'], ax=axes[i])  # Визуализация матрицы
    axes[i].set(title=name, xlabel='Предсказано', ylabel='Истинно')  # Заголовок и оси
plt.tight_layout()  # Расположение элементов
plt.savefig('examples/confusion_matrices.png', dpi=150)  # Сохранение матриц
plt.show()  # Вывод матриц

# %%
plt.figure(figsize=(8, 6))  # Размер графика
for name in models:  # Перебор моделей
    fpr, tpr, thresholds = roc_curve(y_test, probabilities[name])  # Точки ROC-кривой
    plt.plot(fpr, tpr, label=f'{name} (AUC = {metrics[name]["roc_auc"]:.3f})', lw=2)  # Построение кривой
plt.plot([0, 1], [0, 1], 'k--', label='Случайное ранжирование (AUC = 0.5)')  # Диагональ сравнения
plt.xlabel('False Positive Rate')  # Доля ложноположительных ответов
plt.ylabel('True Positive Rate')  # Доля истинноположительных ответов
plt.title('ROC-кривые моделей')  # Заголовок
plt.legend()  # Легенда
plt.grid(alpha=0.3)  # Сетка
plt.tight_layout()  # Расположение элементов
plt.savefig('examples/roc_curves.png', dpi=150)  # Сохранение графика
plt.show()  # Вывод графика

# %%
coefficients = pd.DataFrame({'Feature': feature_cols, 'Coefficient': lr_model.coef_[0]}).sort_values('Coefficient')  # Коэффициенты LR
display(coefficients.sort_values('Coefficient', ascending=False).round(4))  # Таблица коэффициентов
colors = ['#2e8b57' if value > 0 else '#b84b4b' for value in coefficients['Coefficient']]  # Цвет по знаку
plt.figure(figsize=(9, 5))  # Размер графика
plt.barh(coefficients['Feature'], coefficients['Coefficient'], color=colors)  # Горизонтальные столбцы
plt.axvline(0, color='black', linewidth=0.8)  # Линия нулевого коэффициента
plt.xlabel('Коэффициент (логарифм шансов)')  # Подпись оси X
plt.ylabel('Признак')  # Подпись оси Y
plt.title('Коэффициенты Logistic Regression')  # Заголовок
plt.tight_layout()  # Расположение элементов
plt.savefig('examples/lr_coefficients.png', dpi=150)  # Сохранение графика
plt.show()  # Вывод графика

# %%
importances = pd.DataFrame({'Feature': feature_cols, 'Importance': dt_model.feature_importances_}).sort_values('Importance', ascending=False)  # Важность по уменьшению неоднородности
display(importances.round(4))  # Вывод ранжирования
plt.figure(figsize=(9, 5))  # Размер графика
sns.barplot(data=importances, x='Importance', y='Feature', color='steelblue')  # График важности
plt.xlabel('Важность')  # Подпись оси X
plt.ylabel('Признак')  # Подпись оси Y
plt.title('Важность признаков Decision Tree')  # Заголовок
plt.tight_layout()  # Расположение элементов
plt.savefig('examples/dt_importance.png', dpi=150)  # Сохранение графика
plt.show()  # Вывод графика

# %%
def predict_passenger(passenger_data, model, scaler, feature_cols, encoder, use_scaling=True):  # Функция предсказания
    passenger = passenger_data.copy()  # Не изменяем исходный словарь
    passenger['Family_Size'] = passenger['SibSp'] + passenger['Parch'] + 1  # Размер семьи
    passenger['Is_Alone'] = int(passenger['Family_Size'] == 1)  # Индикатор одиночества
    passenger['Sex_Encoded'] = int(encoder.transform([passenger['Sex']])[0])  # Кодирование тем же способом, что при обучении
    passenger['Embarked_Q'] = int(passenger['Embarked'] == 'Q')  # Индикатор порта Q
    passenger['Embarked_S'] = int(passenger['Embarked'] == 'S')  # Индикатор порта S
    X_new = pd.DataFrame([passenger])[feature_cols]  # Таблица с нужным порядком столбцов
    if use_scaling:  # Проверка необходимости масштабирования
        X_new = scaler.transform(X_new)  # Преобразование с сохранёнными параметрами
    prediction = model.predict(X_new)[0]  # Предсказанный класс
    probability = model.predict_proba(X_new)[0, 1]  # Вероятность выживания
    return int(prediction), float(probability)  # Возврат класса и вероятности

# %%
passengers = [  # Пять профилей из методических указаний
    {'Pclass': 1, 'Sex': 'female', 'Age': 25, 'SibSp': 1, 'Parch': 0, 'Fare': 100, 'Embarked': 'C'},  # Пассажир 1
    {'Pclass': 3, 'Sex': 'male', 'Age': 30, 'SibSp': 0, 'Parch': 0, 'Fare': 7.25, 'Embarked': 'S'},  # Пассажир 2
    {'Pclass': 2, 'Sex': 'female', 'Age': 5, 'SibSp': 3, 'Parch': 1, 'Fare': 30, 'Embarked': 'S'},  # Пассажир 3
    {'Pclass': 1, 'Sex': 'male', 'Age': 60, 'SibSp': 0, 'Parch': 0, 'Fare': 200, 'Embarked': 'C'},  # Пассажир 4
    {'Pclass': 3, 'Sex': 'female', 'Age': 22, 'SibSp': 0, 'Parch': 0, 'Fare': 8, 'Embarked': 'Q'}  # Пассажир 5
]  # Конец списка
results = []  # Список результатов
for i, passenger in enumerate(passengers, start=1):  # Перебор пассажиров
    lr_pred, lr_prob = predict_passenger(passenger, lr_model, scaler, feature_cols, le_sex)  # Прогноз LR
    dt_pred, dt_prob = predict_passenger(passenger, dt_model, None, feature_cols, le_sex, False)  # Прогноз DT
    rf_pred, rf_prob = predict_passenger(passenger, rf_model, None, feature_cols, le_sex, False)  # Прогноз RF
    results.append({'№': i, **passenger, 'LR': lr_pred, 'LR, %': lr_prob * 100, 'DT': dt_pred, 'DT, %': dt_prob * 100, 'RF': rf_pred, 'RF, %': rf_prob * 100, 'LR = DT': lr_pred == dt_pred})  # Сохранение данных и прогноза
prediction_table = pd.DataFrame(results)  # Таблица результатов
display(prediction_table.round(2))  # Вывод результатов

# %%
import joblib  # Сериализация объектов
import json  # Запись метаданных
from importlib.metadata import version  # Получение версий библиотек
Path('models').mkdir(exist_ok=True)  # Создание папки моделей при необходимости
joblib.dump(lr_model, 'models/lr_model.pkl')  # Сохранение LR
joblib.dump(dt_model, 'models/dt_model.pkl')  # Сохранение DT
joblib.dump(rf_model, 'models/rf_model.pkl')  # Сохранение RF
joblib.dump(scaler, 'models/scaler.pkl')  # Сохранение масштабировщика
joblib.dump(le_sex, 'models/le_sex.pkl')  # Сохранение кодировщика
joblib.dump({'age_medians': age_medians, 'age_default': age_default, 'embarked_mode': embarked_mode, 'fare_median': fare_median}, 'models/imputation.pkl')  # Сохранение параметров заполнения
with open('models/feature_cols.json', 'w', encoding='utf-8') as f:  # Открытие файла признаков
    json.dump(feature_cols, f, ensure_ascii=False, indent=2)  # Запись списка признаков
with open('models/metrics.json', 'w', encoding='utf-8') as f:  # Открытие файла метрик
    json.dump(metrics, f, ensure_ascii=False, indent=2)  # Запись фактических метрик
with open('models/versions.json', 'w', encoding='utf-8') as f:  # Открытие файла версий
    json.dump({'scikit-learn': version('scikit-learn'), 'numpy': version('numpy'), 'pandas': version('pandas'), 'joblib': version('joblib')}, f, indent=2)  # Запись версий для совместимости
print(sorted(p.name for p in Path('models').iterdir()))  # Проверка созданных файлов

# %%
import requests  # HTTP-запросы
from io import BytesIO  # Чтение двоичных данных из памяти
BASE_URL = 'https://raw.githubusercontent.com/Nelond-prog/ml-course-arhipov/main/module-1-titanic'  # Адрес модуля

def download_file(filename):  # Получение файла из собственного репозитория
    response = requests.get(f'{BASE_URL}/models/{filename}', timeout=5)  # HTTP-запрос с ограничением времени
    response.raise_for_status()  # Проверка статуса запроса
    return response.content  # Содержимое файла

try:  # Попытка загрузить опубликованные объекты
    lr_loaded = joblib.load(BytesIO(download_file('lr_model.pkl')))  # Загрузка LR из GitHub
    dt_loaded = joblib.load(BytesIO(download_file('dt_model.pkl')))  # Загрузка DT из GitHub
    rf_loaded = joblib.load(BytesIO(download_file('rf_model.pkl')))  # Загрузка RF из GitHub
    scaler_loaded = joblib.load(BytesIO(download_file('scaler.pkl')))  # Загрузка масштабировщика
    encoder_loaded = joblib.load(BytesIO(download_file('le_sex.pkl')))  # Загрузка кодировщика
    features_loaded = json.loads(download_file('feature_cols.json'))  # Загрузка списка признаков
    source = 'GitHub Raw'  # Фактический источник загрузки
except requests.RequestException as error:  # Обработка отсутствия доступа к файлам
    print('GitHub недоступен или файлы ещё не опубликованы:', type(error).__name__)  # Честное сообщение
    lr_loaded = joblib.load('models/lr_model.pkl')  # Локальная загрузка LR
    dt_loaded = joblib.load('models/dt_model.pkl')  # Локальная загрузка DT
    rf_loaded = joblib.load('models/rf_model.pkl')  # Локальная загрузка RF
    scaler_loaded = joblib.load('models/scaler.pkl')  # Локальная загрузка масштабировщика
    encoder_loaded = joblib.load('models/le_sex.pkl')  # Локальная загрузка кодировщика
    with open('models/feature_cols.json', encoding='utf-8') as f:  # Открытие локального файла
        features_loaded = json.load(f)  # Чтение списка признаков
    source = 'Локальные файлы (GitHub не подтверждён)'  # Фактический источник
print('Источник:', source)  # Вывод источника

# %%
checks = []  # Таблица проверок
for i, passenger in enumerate(passengers[:3]):  # Первые три примера раздела 9
    for name, loaded, scaled, prefix in [('Logistic Regression', lr_loaded, True, 'LR'), ('Decision Tree', dt_loaded, False, 'DT'), ('Random Forest', rf_loaded, False, 'RF')]:  # Проверка каждой модели
        pred, prob = predict_passenger(passenger, loaded, scaler_loaded, features_loaded, encoder_loaded, scaled)  # Предсказание после загрузки
        original = results[i]  # Исходный прогноз из раздела 9
        same = pred == original[prefix] and np.isclose(prob * 100, original[prefix + ', %'])  # Сравнение класса и вероятности
        checks.append({'Пассажир': i + 1, 'Модель': name, 'Исходный класс': original[prefix], 'После загрузки': pred, 'Вероятность, %': prob * 100, 'Совпадение': same})  # Запись проверки
check_table = pd.DataFrame(checks)  # Формирование таблицы
display(check_table.round(4))  # Вывод результатов
assert check_table['Совпадение'].all()  # Проверка совпадения всех прогнозов
print('Все прогнозы совпадают. Источник:', source)  # Итог проверки
