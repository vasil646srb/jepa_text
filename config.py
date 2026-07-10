import os
import warnings
import torch
import multiprocessing

# ==========================================
# НАСТРОЙКИ ОКРУЖЕНИЯ И ОПТИМИЗАЦИЯ
# ==========================================
os.environ["HF_HUB_ETAG_TIMEOUT"] = "500"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "500"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*nested tensors.*")
warnings.filterwarnings("ignore", message=".*TracerWarning.*")

# Автоматическое определение устройства
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CORES = multiprocessing.cpu_count()

if DEVICE.type == "cuda":
    print(f"🔥 Обнаружена GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    # На GPU используем medium для Tensor Cores
    torch.set_float32_matmul_precision('medium')
else:
    print(f"🔥 GPU не найдена. Используем CPU ({NUM_CORES} потоков)")
    torch.set_num_threads(NUM_CORES)
    # На CPU используем high для AVX2/FMA
    torch.set_float32_matmul_precision('high')


# ==========================================
# КОНФИГУРАЦИЯ
# ==========================================
class Config:
    # Архитектура
    input_dim = 384
    hidden_dim = 256
    embed_dim = 256
    num_layers = 2
    nhead = 4
    max_seq_len = 128

    # Обучение
    batch_size = 512
    learning_rate = 3e-4
    total_steps = 5000
    warmup_steps = 1000
    weight_decay = 1e-4
    max_grad_norm = 1.0

    # JEPA специфика
    ema_tau = 0.996
    mse_weight = 10.0
    var_weight = 1.0
    cov_weight = 0.1
    vicreg_gamma = 1.0

    # Маскирование
    num_mask_blocks = 2
    block_size_range = (0.15, 0.25)

    # Логирование
    save_interval = 1000
    eval_interval = 500
    log_interval = 50

    # Пути
    model_path = "./bge-small-en-v1.5-onnx-Q"
    checkpoint_dir = "./checkpoints"
    shards_dir = "./shards"

    # Параметры пакетной загрузки
    parquet_batch_size = 200
    shard_size = 10000
    num_files_to_process = 10
    examples_per_file = 10000
    delete_parquet_after = True
    total_examples = 0

    # Датасет
    dataset_name = "HuggingFaceFW/fineweb-edu"
    dataset_config = "sample-10BT"
