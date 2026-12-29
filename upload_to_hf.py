"""
📤 Загрузка весов Text-JEPA на HuggingFace Hub
Репозиторий: https://huggingface.co/vasil646srb/jepa_text
"""
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, upload_folder, upload_file

# ==========================================
# НАСТРОЙКИ
# ==========================================
REPO_ID = os.environ.get("JEPA_HF_REPO", "vasil646srb/jepa_text")
CHECKPOINTS_DIR = "./checkpoints"
MODEL_DIR = "./bge-small-en-v1.5-onnx-Q"
PRIVATE = False  # True если хочешь приватный репозиторий

# ==========================================
# ЗАГРУЗКА
# ==========================================
def upload_weights():
    api = HfApi()
    
    # Создаём репозиторий если не существует
    try:
        api.create_repo(repo_id=REPO_ID, exist_ok=True, private=PRIVATE)
        print(f"✅ Репозиторий {REPO_ID} готов")
    except Exception as e:
        print(f"❌ Ошибка создания репозитория: {e}")
        sys.exit(1)
    
    # 1. Загрузка чекпоинтов
    ckpt_path = Path(CHECKPOINTS_DIR)
    if ckpt_path.exists() and list(ckpt_path.glob("*.pt")):
        print(f"\n📤 Загрузка чекпоинтов из {CHECKPOINTS_DIR}...")
        upload_folder(
            folder_path=CHECKPOINTS_DIR,
            path_in_repo="checkpoints",
            repo_id=REPO_ID,
            ignore_patterns=["*.tmp", "*.incomplete"],
        )
        ckpt_files = list(ckpt_path.glob("*.pt"))
        print(f"   ✅ Загружено {len(ckpt_files)} чекпоинтов")
    else:
        print(f"⚠️  Чекпоинты не найдены в {CHECKPOINTS_DIR}")
    
    # 2. Загрузка базовой ONNX модели
    model_path = Path(MODEL_DIR)
    if model_path.exists() and list(model_path.glob("*.onnx")):
        print(f"\n📤 Загрузка базовой модели из {MODEL_DIR}...")
        upload_folder(
            folder_path=MODEL_DIR,
            path_in_repo="bge-small-en-v1.5-onnx-Q",
            repo_id=REPO_ID,
            ignore_patterns=["*.md", "*.txt"],
        )
        print(f"   ✅ Базовая модель загружена")
    else:
        print(f"⚠️  Базовая модель не найдена в {MODEL_DIR}")
    
    # 3. Загрузка конфигов и кода (опционально)
    code_files = ["config.py", "models.py", "losses.py", "dataset.py", 
                  "train_streaming.py", "test_jepa.py"]
    for fname in code_files:
        fpath = Path(fname)
        if fpath.exists():
            upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=f"code/{fname}",
                repo_id=REPO_ID,
            )
    print(f"\n   ✅ Код загружен в code/")
    
    print(f"\n🎉 Готово! Открой: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    upload_weights()
