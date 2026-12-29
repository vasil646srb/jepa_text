import os
import sys
import time
import gc
import numpy as np
import pyarrow.parquet as pq
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download, HfApi

from models import TextJEPAEncoder, JEPAPredictor
from losses import variance_loss, covariance_loss, update_ema, generate_multi_block_mask_gpu
from config import Config, NUM_CORES, print_env_info


def _onnx_providers():
    if (
        os.environ.get("JEPA_ONNX_GPU", "0") == "1"
        and "CUDAExecutionProvider" in ort.get_available_providers()
    ):
        try:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
        except Exception:
            pass
        return [
            ("CUDAExecutionProvider", {
                "device_id": int(os.environ.get("JEPA_ONNX_DEVICE_ID", "0"))
            }),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def ema_tau_at(step, warmup, lo, hi):
    return lo + (hi - lo) * step / max(1, warmup) if step < warmup else hi


class SingleShardDataset(Dataset):
    """Датасет для одного шарда"""
    def __init__(self, emb_file, mask_file, max_seq_len):
        self.max_seq_len = max_seq_len
        self.emb_array = np.load(emb_file, mmap_mode='r')
        self.mask_array = np.load(mask_file, mmap_mode='r')
        
    def __len__(self):
        return len(self.emb_array)
    
    def __getitem__(self, idx):
        emb = torch.from_numpy(np.array(self.emb_array[idx]))
        mask = torch.from_numpy(np.array(self.mask_array[idx]))
        return emb, mask


def collate_batch(batch):
    embeddings, masks = zip(*batch)
    return torch.stack(embeddings), torch.stack(masks)


def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def format_time(seconds):
    return time.strftime("%H:%M:%S", time.gmtime(max(0, seconds)))


def train_on_shard(shard_idx, context_encoder, target_encoder, predictor, 
                   optimizer, scheduler, mask_token, config, device, 
                   steps_per_shard, global_step, scaler):
    """Обучение на одном шарде"""
    if device.type == "cuda":
        torch.cuda.set_device(device)
    
    emb_file = Path(config.shards_dir) / f"embeddings_{shard_idx:03d}.npy"
    mask_file = Path(config.shards_dir) / f"masks_{shard_idx:03d}.npy"
    
    if not emb_file.exists():
        print(f"❌ Шард {shard_idx} не найден!")
        return global_step
    
    print(f"\n📚 Загрузка шарда {shard_idx}...")
    dataset = SingleShardDataset(emb_file, mask_file, config.max_seq_len)
    dataloader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        num_workers=2,
        collate_fn=collate_batch,
        drop_last=True,
        persistent_workers=True
    )
    
    context_encoder.train()
    predictor.train()
    
    avg_step_time, alpha = 0.0, 0.05
    steps_done = 0
    data_iterator = iter(dataloader)
    params = list(context_encoder.parameters()) + list(predictor.parameters()) + [mask_token]
    
    print(f"🎯 Обучение на шарде {shard_idx}: {steps_per_shard} шагов")
    print("-" * 60)
    
    while steps_done < steps_per_shard:
        step_start_time = time.time()
        
        try:
            x, key_padding_mask = next(data_iterator)
        except StopIteration:
            data_iterator = iter(dataloader)
            x, key_padding_mask = next(data_iterator)
        
        x, key_padding_mask = x.to(device), key_padding_mask.to(device)
        data_time = time.time() - step_start_time
        
        batch_size, seq_len, _ = x.shape
        mask = generate_multi_block_mask_gpu(
            batch_size, seq_len, key_padding_mask, 
            config.num_mask_blocks, config.block_size_range, device
        )
        x_context = torch.where(mask.unsqueeze(-1), mask_token, x.clone())
        
        optimizer.zero_grad()
        with torch.no_grad(), torch.autocast(device.type, enabled=scaler.is_enabled()):
            target_tokens, _ = target_encoder(x, key_padding_mask)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            context_tokens, context_pooled = context_encoder(x_context, key_padding_mask)
        
        num_masked_per_seq = mask.sum(dim=1)
        max_masked = num_masked_per_seq.max().item()
        if max_masked == 0:
            steps_done += 1
            global_step += 1
            continue
        
        # Собираем masked позиции (векторизовано, без Python-цикла по батчу)
        masked_positions = torch.argsort((~mask).long(), dim=1, stable=True)[:, :max_masked]
        
        valid_target_mask = torch.arange(max_masked, device=device).unsqueeze(0) < num_masked_per_seq.unsqueeze(1)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            predicted_tokens = predictor(context_tokens, masked_positions, key_padding_mask)
        target_masked = torch.gather(
            target_tokens, 1, 
            masked_positions.unsqueeze(-1).expand(-1, -1, config.embed_dim)
        )
        
        pred_valid = predicted_tokens[valid_target_mask]
        target_valid = target_masked[valid_target_mask]
        
        if pred_valid.numel() == 0:
            steps_done += 1
            global_step += 1
            continue
        
        mse = F.mse_loss(pred_valid.float(), target_valid.float())
        var_l = variance_loss(context_pooled, gamma=config.vicreg_gamma) + variance_loss(pred_valid, gamma=config.vicreg_gamma)
        cov_l = covariance_loss(context_pooled) + covariance_loss(pred_valid)
        
        loss = (config.mse_weight * mse) + (config.var_weight * var_l) + (config.cov_weight * cov_l)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=config.max_grad_norm).item()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tau = ema_tau_at(
            global_step, config.ema_warmup_steps,
            config.ema_tau_min, config.ema_tau
        )
        update_ema(context_encoder, target_encoder, tau=tau)
        
        step_time = time.time() - step_start_time
        avg_step_time = avg_step_time * (1 - alpha) + step_time * alpha
        
        if global_step % config.log_interval == 0:
            with torch.no_grad():
                current_lr = scheduler.get_last_lr()[0]
                valid_tokens_mask = ~key_padding_mask
                actual_mask_pct = (mask.sum().item() / max(valid_tokens_mask.sum().item(), 1)) * 100
            
            print(f"\n[Shard {shard_idx} | Step {global_step}] 📊 LR: {current_lr:.2e}")
            print(f"  ├─ 📉 Total={loss.item():.4f} | MSE={mse.item():.4f} | Var={var_l.item():.4f} | Cov={cov_l.item():.4f}")
            print(f"  ├─ ⚙️  Grad Norm={grad_norm:.3f} | Масок={actual_mask_pct:.1f}%")
            print(f"  └─ ⏱  Шаг={step_time:.3f}s (Data={data_time:.3f}s)")
        
        steps_done += 1
        global_step += 1
    
    del dataloader, dataset, data_iterator
    gc.collect()
    
    return global_step


def save_checkpoint(shard_idx, context_encoder, target_encoder, predictor, 
                    optimizer, scheduler, scaler, mask_token, config, global_step):
    """Сохранение чекпоинта"""
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(config.checkpoint_dir, f"jepa_shard_{shard_idx:03d}.pt")
    torch.save({
        'shard_idx': shard_idx,
        'global_step': global_step,
        'config': vars(config),
        'context_encoder_state': context_encoder.state_dict(),
        'target_encoder_state': target_encoder.state_dict(),
        'predictor_state': predictor.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'scaler_state': scaler.state_dict(),
        'mask_token': mask_token.data,
    }, ckpt_path)
    print(f"\n💾 [ЧЕКПОИНТ] Шард {shard_idx} -> {ckpt_path}\n")


def streaming_train(config):
    """Основной цикл streaming-обучения"""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    print("=" * 70)
    print("🚀 STREAMING ОБУЧЕНИЕ Text-JEPA")
    print("=" * 70)
    print(f"📁 Файлов для обработки: {config.num_files_to_process}")
    print(f"📊 Примеров с каждого файла: {config.examples_per_file}")
    print(f"🔄 Шагов обучения на шард: {config.steps_per_shard}")
    
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(os.environ.get("JEPA_TRAIN_DEVICE", default_device))
    if device.type == "cuda":
        torch.cuda.set_device(device)
        print(f"💻 Устройство: GPU ({torch.cuda.get_device_name(device)})")
    else:
        print(f"💻 Устройство: CPU ({torch.get_num_threads()} потоков)")
    
    # Создаем директории
    shards_dir = Path(config.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    temp_dl_dir = Path(config.shards_dir).parent / "tmp_jepa" / "temp_downloads"
    temp_dl_dir.mkdir(parents=True, exist_ok=True)
    
    # Инициализация моделей
    context_encoder = TextJEPAEncoder(
        config.input_dim, config.hidden_dim, config.embed_dim,
        config.num_layers, config.nhead, config.max_seq_len
    ).to(device)
    target_encoder = TextJEPAEncoder(
        config.input_dim, config.hidden_dim, config.embed_dim,
        config.num_layers, config.nhead, config.max_seq_len
    ).to(device)
    predictor = JEPAPredictor(
        config.embed_dim, config.max_seq_len, config.hidden_dim, config.nhead
    ).to(device)
    mask_token = nn.Parameter(torch.randn(1, 1, config.input_dim, device=device) * 0.02)
    
    # Восстановление из чекпоинта
    start_shard = 0
    global_step = 1
    ckpt = None
    
    if config.resume_checkpoint and os.path.exists(config.resume_checkpoint):
        print(f"🔄 Восстановление из {config.resume_checkpoint}")
        ckpt = torch.load(config.resume_checkpoint, map_location=device, weights_only=False)
        context_encoder.load_state_dict(ckpt['context_encoder_state'])
        target_encoder.load_state_dict(ckpt['target_encoder_state'])
        predictor.load_state_dict(ckpt['predictor_state'])
        mask_token.data = ckpt['mask_token'].to(device)
        start_shard = ckpt['shard_idx'] + 1
        global_step = ckpt['global_step'] + 1
        print(f"   Продолжаем с шарда {start_shard}, шаг {global_step}")
    else:
        target_encoder.load_state_dict(context_encoder.state_dict())
    
    target_encoder.eval()
    for p in target_encoder.parameters():
        p.requires_grad = False
    
    params = list(context_encoder.parameters()) + list(predictor.parameters()) + [mask_token]
    optimizer = optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.cuda.amp.GradScaler(
        enabled=config.use_amp and device.type == "cuda"
    )
    
    if ckpt is not None:
        optimizer.load_state_dict(ckpt['optimizer_state'])
        if 'scaler_state' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state'])
    
    # Подсчет общего числа шагов для scheduler
    total_steps = config.num_files_to_process * config.steps_per_shard
    scheduler = get_lr_scheduler(optimizer, config.warmup_steps, total_steps)
    
    if ckpt is not None:
        if 'scheduler_state' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state'])
    
    # Загрузка ONNX модели
    print("\n📦 Загрузка ONNX модели...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    onnx_files = sorted([f for f in os.listdir(config.model_path) if f.endswith('.onnx')])
    
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = NUM_CORES
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    
    ort_session = ort.InferenceSession(
        os.path.join(config.model_path, onnx_files[0]),
        sess_options=sess_options,
        providers=_onnx_providers()
    )
    expected_inputs = [inp.name for inp in ort_session.get_inputs()]
    
    # Поиск parquet-файлов
    print(f"\n🔍 Поиск parquet-файлов в {config.dataset_name}...")
    api = HfApi()
    all_files = api.list_repo_files(repo_id=config.dataset_name, repo_type="dataset")
    
    config_path = config.dataset_config.replace("-", "/") if config.dataset_config else ""
    parquet_files = [
        f for f in all_files
        if f.endswith('.parquet') and config_path in f
    ]
    parquet_files = sorted(parquet_files)[:config.num_files_to_process]
    
    print(f"✅ Найдено файлов: {len(parquet_files)}")
    
    # Основной цикл
    for file_idx, parquet_path in enumerate(parquet_files):
        if file_idx < start_shard:
            print(f"\n⏭  Пропускаем файл {file_idx} (уже обработан)")
            continue
        
        print(f"\n{'='*70}")
        print(f"📥 ФАЙЛ {file_idx+1}/{len(parquet_files)}: {parquet_path}")
        print(f"{'='*70}")
        
        # 1. Скачивание
        try:
            local_path = hf_hub_download(
                repo_id=config.dataset_name,
                filename=parquet_path,
                repo_type="dataset",
                local_dir=str(temp_dl_dir),
                force_download=False
            )
            file_size_gb = os.path.getsize(local_path) / (1024**3)
            print(f"   ✅ Скачано: {file_size_gb:.2f} GB")
        except Exception as e:
            print(f"   ❌ Ошибка скачивания: {e}")
            continue
        
        # 2. Предвычисление эмбеддингов
        print(f"\n🔧 Предвычисление эмбеддингов...")
        emb_buffer = []
        mask_buffer = []
        file_processed = 0
        onnx_batch_size = int(os.environ.get("JEPA_ONNX_BATCH", "32"))
        
        try:
            parquet_file = pq.ParquetFile(local_path)
            texts_buffer = []
            
            for batch in parquet_file.iter_batches(batch_size=config.parquet_batch_size, columns=['text']):
                if file_processed >= config.examples_per_file:
                    break
                
                df_batch = batch.to_pandas()
                texts = df_batch['text'].dropna().tolist()
                texts = [t for t in texts if isinstance(t, str) and len(t) > 10]
                texts_buffer.extend(texts)
                
                del df_batch, batch
                gc.collect()
                
                while len(texts_buffer) >= onnx_batch_size and file_processed < config.examples_per_file:
                    onnx_texts = texts_buffer[:onnx_batch_size]
                    texts_buffer = texts_buffer[onnx_batch_size:]
                    
                    try:
                        inputs = tokenizer(
                            onnx_texts, padding='max_length', truncation=True,
                            max_length=config.max_seq_len, return_tensors="np"
                        )
                        
                        ort_inputs = {
                            "input_ids": inputs["input_ids"].astype(np.int64),
                            "attention_mask": inputs["attention_mask"].astype(np.int64)
                        }
                        
                        if "token_type_ids" in expected_inputs:
                            if "token_type_ids" in inputs:
                                ort_inputs["token_type_ids"] = inputs["token_type_ids"].astype(np.int64)
                            else:
                                ort_inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"], dtype=np.int64)
                        
                        outputs = ort_session.run(None, ort_inputs)
                        embeddings = outputs[0].astype(np.float32)
                        
                        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
                        embeddings = embeddings / np.maximum(norms, 1e-9)
                        masks = (inputs["attention_mask"] == 0)
                        
                        emb_buffer.append(embeddings)
                        mask_buffer.append(masks)
                        
                    except Exception as e:
                        print(f"\n   ⚠️  Ошибка инференса: {e}")
                        continue
                    
                    file_processed += len(onnx_texts)
                    
                    if file_processed % 1000 < onnx_batch_size:
                        print(f"\r   📊 Обработано: {file_processed}/{config.examples_per_file}", end='', flush=True)
                
                if file_processed >= config.examples_per_file:
                    break
        
        except Exception as e:
            print(f"\n   ❌ Ошибка чтения: {e}")
        
        # Сохранение шарда
        if emb_buffer:
            all_embs = np.concatenate(emb_buffer, axis=0)
            all_masks = np.concatenate(mask_buffer, axis=0)
            
            emb_path = shards_dir / f"embeddings_{file_idx:03d}.npy"
            mask_path = shards_dir / f"masks_{file_idx:03d}.npy"
            
            np.save(emb_path, all_embs)
            np.save(mask_path, all_masks)
            print(f"\n   💾 Шард создан: {len(all_embs)} примеров")
            
            del all_embs, all_masks, emb_buffer, mask_buffer
            gc.collect()
            
            # 3. Обучение на шарде
            global_step = train_on_shard(
                file_idx, context_encoder, target_encoder, predictor,
                optimizer, scheduler, mask_token, config, device,
                config.steps_per_shard, global_step, scaler
            )
            
            # 4. Сохранение чекпоинта
            save_checkpoint(
                file_idx, context_encoder, target_encoder, predictor,
                optimizer, scheduler, scaler, mask_token, config, global_step
            )
            
            # 5. Удаление шарда
            try:
                emb_path.unlink()
                mask_path.unlink()
                print(f"   🗑  Шард удален (освобождено место)")
            except Exception as e:
                print(f"   ⚠️  Не удалось удалить шард: {e}")
        
        # 6. Удаление parquet
        if config.delete_parquet_after:
            try:
                os.remove(local_path)
                print(f"   🗑  Parquet удален (освобождено {file_size_gb:.2f} GB)")
            except Exception as e:
                print(f"   ⚠️  Не удалось удалить parquet: {e}")
        
        print(f"\n✅ Файл {file_idx+1} полностью обработан")
    
    # Финальный чекпоинт
    save_checkpoint(
        len(parquet_files), context_encoder, target_encoder, predictor,
        optimizer, scheduler, scaler, mask_token, config, global_step
    )
    
    print("\n" + "="*70)
    print("🎉 STREAMING ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("="*70)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Text-JEPA Streaming Training")
    parser.add_argument("--num-files", type=int, default=10, help="Количество parquet-файлов для обработки")
    parser.add_argument("--examples-per-file", type=int, default=10000, help="Примеров с каждого файла")
    parser.add_argument("--steps-per-shard", type=int, default=1000, help="Шагов обучения на шард")
    parser.add_argument("--resume", type=str, default=None, help="Путь к чекпоинту для восстановления")
    args = parser.parse_args()
    
    print_env_info()
    config = Config()
    config.num_files_to_process = args.num_files
    config.examples_per_file = args.examples_per_file
    config.steps_per_shard = args.steps_per_shard
    config.resume_checkpoint = args.resume
    
    print(f"🎯 Конфигурация:")
    print(f"   Файлов: {config.num_files_to_process}")
    print(f"   Примеров/файл: {config.examples_per_file}")
    print(f"   Шагов/шард: {config.steps_per_shard}")
    print(f"   Всего примеров: {config.num_files_to_process * config.examples_per_file}")
    print(f"   Всего шагов: {config.num_files_to_process * config.steps_per_shard}")
    
    streaming_train(config)


if __name__ == "__main__":
    main()