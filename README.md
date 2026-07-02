[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow)](https://huggingface.co/vasil646/jepa_text)

# Text-JEPA: Streaming Self-Supervised Learning

Модульная реализация **Text-JEPA** (Joint Embedding Predictive Architecture) для обучения семантических эмбеддингов. Поддерживает **NVIDIA GPU** (CUDA) и **CPU** (AVX2/FMA) с автоматическим определением устройства. Использует **Streaming Pipeline** для обучения на сотнях гигабайт данных при минимальных требованиях к дисковому пространству.

## 🚀 Ключевые особенности

-   **GPU/CPU Auto-Detection**: Автоматически использует NVIDIA GPU если доступна, иначе оптимизируется под CPU (AVX2/FMA)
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
    ├── main.py                # Точка входа (классический режим)
    ├── bge-small-en-v1.5-onnx-Q/  # Базовая ONNX модель (не в git)
    ├── checkpoints/           # Веса модели (не в git)
    └── shards/                # Временные шарды (не в git)

## ⚙️ Установка

### Требования
-   Python 3.10+
-   **GPU**: NVIDIA GPU с CUDA 11.8+ (рекомендуется)
-   **CPU**: Поддержка AVX2 и FMA (lscpu | grep -E "avx2|fma")

### Настройка окружения

    python3 -m venv .venv
    source .venv/bin/activate

    # Для NVIDIA GPU (CUDA 12.x)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

    # Или для CPU-only
    # pip install torch numpy transformers onnxruntime pyarrow huggingface_hub

    # Общие зависимости
    pip install numpy transformers onnxruntime pyarrow huggingface_hub

### Проверка GPU

    python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

## 🏃 Использование

### Streaming Обучение

    # Автоопределение GPU/CPU происходит автоматически
    python train_streaming.py \
        --num-files 50 \
        --examples-per-file 10000 \
        --steps-per-shard 1000

    # Восстановление из чекпоинта
    python train_streaming.py \
        --num-files 50 \
        --examples-per-file 10000 \
        --steps-per-shard 1000 \
        --resume ./checkpoints/jepa_shard_020.pt

### Тестирование

    python test_jepa.py

**7 тестов:** Парафразы · Белая ворона · Шум · Асимметричный поиск · Тонкие смыслы · Кластеризация · Иерархия

## 📊 Конфигурация

| Параметр | Значение | Описание |
|----------|----------|----------|
| embed_dim | 128 | Размерность выходных эмбеддингов |
| hidden_dim | 256 | Внутренняя размерность трансформера |
| num_layers | 2 | Слои Transformer Encoder |
| batch_size | 256 | Увеличьте до 512-1024 на GPU |
| learning_rate | 3e-4 | Cosine annealing с warmup |
| ema_tau | 0.996 | EMA для target encoder |

> 💡 **Совет для GPU:** При наличии видеокарты с 8+ GB VRAM увеличьте batch_size до 512 или 1024 в config.py для ускорения обучения в 3-5 раз.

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
