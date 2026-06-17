# Прогнозирование стоимости недвижимости (USA Housing)

**Пример проекта для практики "Архитектор ИИ"**

Полный цикл ML-проекта: от исследовательского анализа данных до развёртывания модели в виде REST API.

## Датасет

**King County House Sales** (Kaggle) — 21 613 записей о продажах недвижимости в округе Кинг, штат Вашингтон (США).

- Источник: [harlfoxem/housesalesprediction](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)
- Целевая переменная: `price` — стоимость объекта (USD)
- Признаки (18): bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, grade, sqft_above, sqft_basement, yr_built, yr_renovated, zipcode, lat, long, sqft_living15, sqft_lot15

## Структура репозитория

```
├── README.md                 # Описание проекта
├── requirements.txt          # Зависимости Python
├── Dockerfile                # Docker-образ для API
├── .gitignore                # Игнорируемые файлы
├── config.yaml               # Конфигурация (пути, гиперпараметры)
│
├── src/                      # Исходный код
│   ├── __init__.py
│   ├── train.py              # Обучение модели
│   ├── predict.py            # Инференс (загрузка + предсказание)
│   ├── api.py                # FastAPI-сервис
│   └── utils.py              # Вспомогательные функции
│
├── notebooks/                # Jupyter ноутбуки
│   └── exploratory_analysis.ipynb  # EDA и baseline
│
├── models/                   # Сериализованные модели
│   └── .gitkeep
│
├── tests/                    # Тесты
│   ├── __init__.py
│   └── test_api.py           # Тесты для API
│
└── scripts/                  # Скрипты для развёртывания
    ├── deploy.sh             # Сборка и запуск Docker
    └── test_request.sh       # Тестовые запросы к API
```

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Запуск ноутбука с EDA и обучением

```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

После выполнения ноутбука модель сохранится в `models/baseline_model.pkl`.

### 3. Запуск API

```bash
# Через uvicorn
uvicorn src.api:app --reload --port 8000

# Или через Docker
docker build -t housing-price-api .
docker run -p 8000:8000 housing-price-api
```

### 4. Тестирование API

```bash
# Health check
curl http://localhost:8000/health

# Предсказание
bash scripts/test_request.sh
```

## Эндпоинты API

| Метод | Путь              | Описание                          |
|-------|-------------------|-----------------------------------|
| GET   | /health           | Проверка состояния сервиса        |
| POST  | /predict          | Предсказание для одного объекта   |
| POST  | /predict/batch    | Пакетное предсказание (до 1000)   |

Документация Swagger: http://localhost:8000/docs

## Модель

- **Алгоритм:** LinearRegression (scikit-learn)
- **Метрики на тесте:**
  - MAE:  ~127 500
  - RMSE: ~212 500
  - R²:   ~0.70