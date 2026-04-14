# Улучшение baseline-модели через MLflow

## Описание проекта

Проект посвящён улучшению baseline-модели прогнозирования стоимости недвижимости для сервиса Яндекс Недвижимость.

В рамках работы реализованы:

- регистрация baseline-модели в MLflow Model Registry;
- EDA и логирование артефактов в MLflow;
- генерация признаков через `ColumnTransformer` и `Pipeline`;
- отбор признаков через `mlxtend`;
- подбор гиперпараметров через `Optuna` и `RandomizedSearchCV`;
- регистрация новых версий модели в MLflow Model Registry.

Проект выполнен в формате одного Jupyter Notebook, как требуется по заданию.

---

## Структура репозитория

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── mlflow_server
│   ├── register_baseline.py
│   └── start_mlflow.sh
└── model_improvement
    ├── fitted_model.pkl
    └── model_improvement_ideal.ipynb
```

### **Для хранения артефактов MLflow использовался бакет: s3-student-mle-20250906-32f997b9fa**
---

## Используемые инструменты

- Python 3.10
- MLflow
- PostgreSQL
- S3 Object Storage
- pandas
- scikit-learn
- optuna
- mlxtend
- autofeat
- matplotlib
- seaborn

---

## Подготовка окружения

Создать виртуальное окружение и установить зависимости:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Переменные окружения

В корне проекта должен быть файл `.env` с параметрами для:

- MLflow Tracking Server
- PostgreSQL
- S3 Object Storage
- источника обучающих данных

Пример обязательных переменных:

```env
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=real_estate_model_improvement
MLFLOW_MODEL_NAME=real-estate-price-model

MLFLOW_DB_HOST=...
MLFLOW_DB_PORT=5432
MLFLOW_DB_NAME=...
MLFLOW_DB_USER=...
MLFLOW_DB_PASSWORD=...

MLFLOW_S3_ENDPOINT_URL=...
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
S3_BUCKET_NAME=...

DATA_DB_HOST=...
DATA_DB_PORT=5432
DATA_DB_NAME=...
DATA_DB_USER=...
DATA_DB_PASSWORD=...
DATA_SOURCE_TABLE=clean_real_estate
DATA_SOURCE_SCHEMA=...
```

Примечание: для воспроизводимой регистрации baseline-модели в репозиторий включён файл `model_improvement/fitted_model.pkl`. Он используется как baseline-артефакт, если исходный путь из проекта Airflow недоступен в текущем окружении.

---

## Запуск MLflow

Из корня проекта:

```bash
chmod +x mlflow_server/start_mlflow.sh
./mlflow_server/start_mlflow.sh
```

После запуска MLflow доступен по адресу:

```text
http://127.0.0.1:5000
```

---

## Регистрация baseline-модели

```bash
python mlflow_server/register_baseline.py
```

---

## Запуск ноутбука

```bash
jupyter notebook
```

Далее открыть ноутбук:

```text
model_improvement/model_improvement_ideal.ipynb
```

---

## Что должно получиться в MLflow

В рамках одного эксперимента должны быть залогированы:

- baseline-модель;
- модель после генерации признаков;
- модель после отбора признаков;
- финальная модель после подбора гиперпараметров.

В MLflow Model Registry должно быть не менее 4 версий модели.

---

## Результаты экспериментов

В MLflow Tracking Server и Model Registry были зарегистрированы все обязательные этапы проекта.

### Финальный запуск Stage 5

- **run_id:** `4e3976ef7cf64e2e8cba66eccf09ba9c`
- **registered model name:** `real-estate-price-model`
- **model version:** `15`

### Сравнение метрик на holdout-выборке

| stage | r2 | mae | rmse |
|---|---:|---:|---:|
| baseline_holdout | 0.705081 | 1.981659e+06 | 2.605165e+06 |
| feature_engineering | 0.730596 | 1.885984e+06 | 2.489926e+06 |
| feature_selection_forward | 0.659905 | 2.098120e+06 | 2.797591e+06 |
| final_random_search | 0.632042 | 2.191162e+06 | 2.909934e+06 |

### Краткий вывод по качеству модели

Лучший результат был получен на этапе **feature engineering**:

- `R²` вырос с `0.705081` до `0.730596`
- `MAE` снизился с `1.981659e+06` до `1.885984e+06`
- `RMSE` снизился с `2.605165e+06` до `2.489926e+06`

Этапы **feature selection** и **hyperparameter tuning** не улучшили качество на holdout-выборке относительно baseline и Stage 3, но были полностью выполнены и залогированы в MLflow в рамках одного эксперимента.

---

## Особенности реализации

Ноутбук адаптирован под слабую ВМ:

- ограничен `n_jobs`;
- уменьшены размеры выборок для тяжёлых этапов;
- добавлено кэширование промежуточных результатов;
- снижена нагрузка на CPU и память при подборе гиперпараметров и отборе признаков.

---

## Примечание

Проект ориентирован на воспроизводимость экспериментов и корректную организацию MLflow-пайплайна, включая:

- логирование параметров;
- логирование метрик;
- логирование артефактов;
- регистрацию моделей;
- использование `sklearn.Pipeline` для трансформации признаков и обучения модели.
