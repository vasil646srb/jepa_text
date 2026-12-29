[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow)](https://huggingface.co/vasil646srb/jepa_text)

# Text-JEPA: Streaming Self-Supervised Learning

Модульная реализация **Text-JEPA** (Joint Embedding Predictive Architecture) для обучения семантических эмбеддингов. Поддерживает **NVIDIA GPU** (CUDA) и **CPU** (AVX2/FMA) с автоматическим определением устройства. Использует **Streaming Pipeline** для обучения на сотнях гигабайт данных при минимальных требованиях к дисковому пространству.

## 🚀 Ключевые особенности

-   **GPU/CPU Auto-Detection**: Автоматически выбирает CUDA или CPU; устройство можно задать через `JEPA_TRAIN_DEVICE`
-   **Streaming Architecture**: Скачивание → Инференс → Обучение → Удаление. Не требует хранения всего датасета
-   **Modular Design**: Чистая архитектура (models, losses, dataset, config)
-   **VICReg Loss**: Предотвращение коллапса представлений через variance/covariance регуляризацию
-   **Auto-Resume**: Восстановление обучения с любого чекпоинта
-   **7 Evaluation Tasks**: Парафразы, кластеризация, иерархия понятий и др.

## 📁 Структура проекта

    jepa_text/
    ├── config.py              # Автоопределение GPU/CPU, гиперпараметры
    ├── models.py              # TextJEPAEncoder, JEPAPredictor
    ├── losses.py              # VICReg, EMA, генерация масок
    ├── dataset.py             # ShardedEmbeddingsDataset (mmap)
    ├── precompute.py          # Предвычисление BGE-эмбеддингов
    ├── train_streaming.py     # Streaming обучение JEPA
    ├── test_jepa.py           # 7 тестов качества эмбеддингов
    ├── bge-small-en-v1.5-onnx-Q/  # Базовая ONNX модель (не в git)
    ├── checkpoints/           # Веса модели (не в git)
    └── shards/                # Временные шарды (не в git)

## ⚙️ Установка

### Требования
-   Python 3.10+
-   **GPU**: NVIDIA GPU с CUDA 11.8+ (рекомендуется)
-   **CPU**: Поддержка AVX2 и FMA (lscpu | grep -E "avx2|fma")

### Настройка окружения

    ./run.sh
    source .venv/bin/activate  # локальный запуск вне Kaggle

### Проверка GPU

    python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

## 🏃 Использование

### Streaming Обучение

    # Автоопределение GPU/CPU происходит автоматически
    python train_streaming.py \
        --num-files 14 \
        --examples-per-file 10000 \
        --steps-per-shard 1000

    # Восстановление из чекпоинта
    python train_streaming.py \
        --num-files 14 \
        --examples-per-file 10000 \
        --steps-per-shard 1000 \
        --resume ./checkpoints/jepa_shard_020.pt

### Тестирование

    python test_jepa.py
    python test_jepa.py --baseline-bge

Обе команды запускают одни и те же 7 задач: парафразы · белая ворона · устойчивость к шуму · асимметричный поиск · тонкие смыслы · кластеризация · иерархия. `--baseline-bge` сравнивает mean-pooled BGE без JEPA-чекпоинта.

По умолчанию тест загружает чекпоинт с наибольшим номером шага из `checkpoints/`. Можно указать конкретный файл переменной `JEPA_CKPT`. Базовая ONNX-модель берётся из `./bge-small-en-v1.5-onnx-Q`; чтобы использовать другой каталог, сохраните его путь в `models/current.txt`.

### Настройки устройства и ONNX Runtime

- `JEPA_TRAIN_DEVICE=cuda:0` — устройство обучения; по умолчанию выбирается `cuda:0`, если CUDA доступна, иначе `cpu`.
- `JEPA_ONNX_GPU=1` — включить CUDA Execution Provider ONNX Runtime, если он установлен и доступен. По умолчанию инференс ONNX идёт на CPU.
- `JEPA_ONNX_DEVICE_ID=0` — индекс GPU для ONNX Runtime.
- `JEPA_ONNX_BATCH=32` — размер батча ONNX-инференса в streaming-обучении и `precompute.py`.
- `JEPA_TMP_DIR=./tmp_jepa/temp_downloads` — каталог временных загрузок в `precompute.py`.
- `JEPA_FORCE_RECOMPUTE=y` — пересоздать уже существующие шарды без интерактивного вопроса; любое другое значение оставляет их без изменений.

## 📊 Конфигурация

| Параметр | Значение | Описание |
|----------|----------|----------|
| embed_dim | 256 | Размерность выходных эмбеддингов |
| hidden_dim | 256 | Внутренняя размерность трансформера |
| num_layers | 2 | Слои Transformer Encoder |
| batch_size | 512 | Размер батча обучения |
| learning_rate | 3e-4 | Cosine annealing с warmup |
| ema_tau | 0.996 | EMA для target encoder |

> 💡 **Совет для GPU:** При наличии видеокарты с 8+ GB VRAM увеличьте batch_size до 512 или 1024 в config.py для ускорения обучения в 3-5 раз.

### Kaggle

На Kaggle запускайте `./run.sh`, затем команды обучения из раздела выше. Установщик не заменяет уже установленный CUDA PyTorch. Для обычной локальной установки активируйте созданное окружение командой `source .venv/bin/activate`. Стандартная Kaggle-сессия ограничена 12 часами, недельный лимит зависит от аккаунта и доступной квоты (часто около 30 GPU-часов). Сохраняйте нужные чекпоинты и данные из `/kaggle/working` как output/version ноутбука перед завершением сессии.

> **Важно:** `steps_per_shard × batch_size / examples_per_file` — приблизительное число эпох на шард. Держите его в диапазоне 30–60; значение около 700 приведёт к многократному переобучению на каждом шарде.

## 📈 Ожидаемая динамика

| Шаг | MSE | Var | Cov | Комментарий |
|-----|-----|-----|-----|-------------|
| 1K | 0.14 | 0.18 | 3.6 | Начало обучения |
| 5K | 0.08 | 0.02 | 2.3 | Формирование семантики |
| 10K | 0.07 | 0.01 | 1.7 | Стабильная конвергенция |
| 50K | ~0.05 | ~0.01 | ~1.3 | Зрелая модель |

## 📄 Лицензия

MIT License

## 🙏 Acknowledgments

-   [BGE-Small-EN-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) — базовая модель
-   [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — датасет
-   [VICReg](https://arxiv.org/abs/2105.04906) — регуляризация
-   [I-JEPA](https://arxiv.org/abs/2301.08243) — оригинальная архитектура
