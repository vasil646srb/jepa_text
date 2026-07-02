import os
import warnings
import torch
import multiprocessing

# ==========================================
# НАСТРОЙКИ ОКРУЖЕНИЯ И ОПТИМИЗАЦИЯ CPU
# ==========================================
os.environ["HF_HUB_ETAG_TIMEOUT"] = "500"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "500"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*nested tensors.*")
warnings.filterwarnings("ignore", message=".*TracerWarning.*")

# Автоматически берем все доступные логические ядра
NUM_CORES = multiprocessing.cpu_count()
torch.set_num_threads(NUM_CORES)
torch.set_float32_matmul_precision('high')
print(f"🔥 PyTorch настроен на использование {NUM_CORES} потоков (AVX2/FMA активны)")


# ==========================================
# КОНФИГУРАЦИЯ
# ==========================================
class Config:
    # Архитектура
    input_dim = 384              # BGE-small output dimension
    hidden_dim = 256             # Transformer hidden dimension
    embed_dim = 128              # Output embedding dimension
    num_layers = 2               # Number of Transformer layers
    nhead = 4                    # Number of attention heads
    max_seq_len = 128             # Maximum sequence length

    # Обучение
    batch_size = 256
    learning_rate = 3e-4
    total_steps = 5000
    warmup_steps = 1000
    weight_decay = 1e-4
    max_grad_norm = 1.0

    # JEPA специфика
    ema_tau = 0.996              # EMA smoothing factor [0, 1]
    mse_weight = 10.0            # Weight for MSE loss
    var_weight = 1.0             # Weight for variance loss (VICReg)
    cov_weight = 0.1             # Weight for covariance loss (VICReg)
    vicreg_gamma = 1.0           # VICReg gamma parameter for variance

    # Маскирование
    num_mask_blocks = 2          # Number of blocks to mask
    block_size_range = (0.15, 0.25)  # (min_ratio, max_ratio) for block size

    # Логирование
    save_interval = 1000
    eval_interval = 500
    log_interval = 50

    # Пути
    model_path = "./bge-small-en-v1.5-onnx-Q"
    checkpoint_dir = "./checkpoints"
    shards_dir = "./shards"

    # Параметры пакетной загрузки (precompute)
    parquet_batch_size = 200     # Batch size for reading parquet
    shard_size = 10000           # Size of each shard in examples
    num_files_to_process = 10    # Number of files to process
    examples_per_file = 10000    # Examples to extract from each file
    delete_parquet_after = True  # Delete parquet files after processing
    total_examples = 0            # Will be computed if 0

    # Датасет
    dataset_name = "HuggingFaceFW/fineweb-edu"
    dataset_config = "sample-10BT"

    def validate(self):
        """
        Валидирует все параметры конфигурации.
        Выбрасывает исключение если параметры невалидны.
        """
        errors = []

        # Архитектура
        if self.input_dim <= 0:
            errors.append(f"input_dim должен быть > 0, получен {self.input_dim}")
        if self.hidden_dim <= 0:
            errors.append(f"hidden_dim должен быть > 0, получен {self.hidden_dim}")
        if self.embed_dim <= 0:
            errors.append(f"embed_dim должен быть > 0, получен {self.embed_dim}")
        if self.num_layers <= 0:
            errors.append(f"num_layers должен быть > 0, получен {self.num_layers}")
        if self.nhead <= 0 or self.hidden_dim % self.nhead != 0:
            errors.append(f"nhead ({self.nhead}) должен делить hidden_dim ({self.hidden_dim})")
        if self.max_seq_len <= 0:
            errors.append(f"max_seq_len должен быть > 0, получен {self.max_seq_len}")

        # Обучение
        if self.batch_size <= 0:
            errors.append(f"batch_size должен быть > 0, получен {self.batch_size}")
        if self.learning_rate <= 0:
            errors.append(f"learning_rate должен быть > 0, получен {self.learning_rate}")
        if self.total_steps <= 0:
            errors.append(f"total_steps должен быть > 0, получен {self.total_steps}")
        if self.warmup_steps < 0 or self.warmup_steps >= self.total_steps:
            errors.append(f"warmup_steps ({self.warmup_steps}) должен быть в [0, {self.total_steps})")
        if self.weight_decay < 0:
            errors.append(f"weight_decay должен быть >= 0, получен {self.weight_decay}")
        if self.max_grad_norm <= 0:
            errors.append(f"max_grad_norm должен быть > 0, получен {self.max_grad_norm}")

        # JEPA параметры
        if self.ema_tau < 0 or self.ema_tau > 1:
            errors.append(f"ema_tau должен быть в [0, 1], получен {self.ema_tau}")
        if self.mse_weight < 0:
            errors.append(f"mse_weight должен быть >= 0, получен {self.mse_weight}")
        if self.var_weight < 0:
            errors.append(f"var_weight должен быть >= 0, получен {self.var_weight}")
        if self.cov_weight < 0:
            errors.append(f"cov_weight должен быть >= 0, получен {self.cov_weight}")
        if self.vicreg_gamma <= 0:
            errors.append(f"vicreg_gamma должен быть > 0, получен {self.vicreg_gamma}")

        # Маскирование
        if self.num_mask_blocks <= 0:
            errors.append(f"num_mask_blocks должен быть > 0, получен {self.num_mask_blocks}")
        if len(self.block_size_range) != 2 or not (0 < self.block_size_range[0] < self.block_size_range[1] <= 1):
            errors.append(f"block_size_range должен быть (min, max) в (0, 1], получен {self.block_size_range}")

        # Логирование
        if self.save_interval <= 0:
            errors.append(f"save_interval должен быть > 0, получен {self.save_interval}")
        if self.eval_interval <= 0:
            errors.append(f"eval_interval должен быть > 0, получен {self.eval_interval}")
        if self.log_interval <= 0:
            errors.append(f"log_interval должен быть > 0, получен {self.log_interval}")

        # Precompute параметры
        if self.parquet_batch_size <= 0:
            errors.append(f"parquet_batch_size должен быть > 0, получен {self.parquet_batch_size}")
        if self.shard_size <= 0:
            errors.append(f"shard_size должен быть > 0, получен {self.shard_size}")
        if self.num_files_to_process <= 0:
            errors.append(f"num_files_to_process должен быть > 0, получен {self.num_files_to_process}")
        if self.examples_per_file <= 0:
            errors.append(f"examples_per_file должен быть > 0, получен {self.examples_per_file}")

        if errors:
            print("\n❌ ОШИБКИ В КОНФИГУРАЦИИ:")
            for i, err in enumerate(errors, 1):
                print(f"   {i}. {err}")
            raise ValueError(f"Конфигурация содержит {len(errors)} ошибок")

        print("✅ Конфигурация валидна\n")

    def __repr__(self):
        """Красивый вывод конфигурации."""
        lines = ["🎛️  CONFIG:"]
        for key, value in vars(self).items():
            if not key.startswith('_'):
                lines.append(f"  {key:20s} = {value}")
        return "\n".join(lines)


# Пример использования:
if __name__ == "__main__":
    config = Config()
    config.validate()
    print(config)
