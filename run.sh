#!/bin/bash

# Останавливать скрипт при любой ошибке
set -e

echo "=== 1. Обновление системных пакетов и установка зависимостей ==="
sudo apt update
sudo apt install python3-venv python3-pip libgomp1 build-essential -y

echo "=== 2. Создание виртуального окружения Python ==="
# Если папка .venv уже существует, удалим её для чистой установки
if [ -d ".venv" ]; then
    echo "Удаляем старое окружение .venv..."
    rm -rf .venv
fi

python3 -m venv .venv

echo "=== 3. Активация окружения и обновление pip ==="
source .venv/bin/activate
pip install --upgrade pip

echo "=== 4. Установка облегченной версии PyTorch (CPU) ==="
# Ставим строго CPU версию, чтобы не забить флешку/ОЗУ тяжелыми CUDA-драйверами
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo "=== 5. Установка остальных ML-библиотек ==="
pip install transformers huggingface_hub onnxruntime pyarrow pandas numpy

echo "=== 6. Проверка установки PyTorch ==="
python3 -c "import torch; print('Успех! PyTorch инициализирован. Версия:', torch.__version__)"

echo "===================================================="
echo " Всё готово! Окружение настроено и активировано."
echo " Для запуска вашего скрипта выполните:"
echo " python3 train_jepa_unified.py --all"
echo "===================================================="
