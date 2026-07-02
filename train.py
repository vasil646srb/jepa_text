import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader

from models import TextJEPAEncoder, JEPAPredictor
from dataset import ShardedEmbeddingsDataset, collate_shards
from losses import variance_loss, covariance_loss, update_ema, generate_multi_block_mask_gpu


def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    """
    LR scheduler с warmup линейно, потом cosine decay.
    """
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def format_time(seconds):
    """Форматирует секунды в HH:MM:SS."""
    return time.strftime("%H:%M:%S", time.gmtime(max(0, seconds)))


def validate_config(config):
    """
    Валидирует параметры конфигурации перед обучением.
    """
    errors = []

    if config.learning_rate <= 0:
        errors.append("learning_rate должен быть > 0")
    if config.batch_size <= 0:
        errors.append("batch_size должен быть > 0")
    if config.total_steps <= 0:
        errors.append("total_steps должен быть > 0")
    if config.warmup_steps >= config.total_steps:
        errors.append("warmup_steps должен быть < total_steps")
    if config.ema_tau < 0 or config.ema_tau > 1:
        errors.append("ema_tau должен быть в [0, 1]")
    if config.mse_weight < 0 or config.var_weight < 0 or config.cov_weight < 0:
        errors.append("weights (mse, var, cov) должны быть >= 0")
    if config.max_grad_norm <= 0:
        errors.append("max_grad_norm должен быть > 0")
    if config.num_mask_blocks <= 0:
        errors.append("num_mask_blocks должен быть > 0")

    if errors:
        print("❌ Ошибки в конфигурации:")
        for err in errors:
            print(f"   - {err}")
        sys.exit(1)

    print("✅ Конфигурация валидна")


def evaluate(context_encoder, target_encoder, predictor, eval_dataloader, device, config, mask_token, num_batches=20):
    """
    Эвалуация модели на отдельном датасете.
    Считает MSE и cosine similarity для masked предсказаний.
    """
    context_encoder.eval()
    predictor.eval()
    total_mse, total_cos_sim, count = 0.0, 0.0, 0

    with torch.no_grad():
        for i, (x, key_padding_mask) in enumerate(eval_dataloader):
            if i >= num_batches:
                break
            if x.size(0) != config.batch_size:
                continue

            x, key_padding_mask = x.to(device), key_padding_mask.to(device)

            # Генерируем маску для маскирования
            mask = generate_multi_block_mask_gpu(
                x.size(0), x.size(1), key_padding_mask,
                config.num_mask_blocks, config.block_size_range, device
            )

            # Применяем маску к входу
            x_context = torch.where(mask.unsqueeze(-1), mask_token, x.clone())

            # Forward pass
            context_tokens, _ = context_encoder(x_context, key_padding_mask)
            target_tokens, _ = target_encoder(x, key_padding_mask)

            # Собираем masked позиции
            num_masked_per_seq = mask.sum(dim=1)
            max_masked = num_masked_per_seq.max().item()
            if max_masked == 0:
                continue

            masked_positions = torch.zeros(x.size(0), max_masked, dtype=torch.long, device=device)
            for b in range(x.size(0)):
                n = num_masked_per_seq[b].item()
                if n > 0:
                    masked_positions[b, :n] = mask[b].nonzero(as_tuple=True)[0]

            valid_target_mask = torch.arange(max_masked, device=device).unsqueeze(0) < num_masked_per_seq.unsqueeze(1)

            # Предсказание
            predicted_tokens = predictor(context_tokens, masked_positions, key_padding_mask)
            target_masked = torch.gather(
                target_tokens, 1,
                masked_positions.unsqueeze(-1).expand(-1, -1, config.embed_dim)
            )

            # Берём только валидные предсказания
            pred_valid = predicted_tokens[valid_target_mask]
            target_valid = target_masked[valid_target_mask]

            if pred_valid.numel() > 0:
                total_mse += F.mse_loss(pred_valid, target_valid).item()
                total_cos_sim += F.cosine_similarity(pred_valid, target_valid, dim=-1).mean().item()
                count += 1

    context_encoder.train()
    predictor.train()

    avg_mse = total_mse / max(1, count)
    avg_cos_sim = total_cos_sim / max(1, count)
    return avg_mse, avg_cos_sim


def save_checkpoint(step, context_encoder, target_encoder, predictor, optimizer, scheduler, mask_token, config):
    """Сохраняет чекпоинт с полным состоянием."""
    pct = int((step / config.total_steps) * 100)
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(config.checkpoint_dir, f"jepa_model_{pct}pct.pt")

    torch.save({
        'step': step,
        'percentage': pct,
        'config': vars(config),
        'context_encoder_state': context_encoder.state_dict(),
        'target_encoder_state': target_encoder.state_dict(),
        'predictor_state': predictor.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'mask_token': mask_token.data,
    }, ckpt_path)
    print(f"\n💾 [ЧЕКПОИНТ] {pct}% -> {ckpt_path}\n")


def train_jepa(config, resume_checkpoint=None):
    """Основной цикл обучения Text-JEPA."""
    print("=" * 60)
    print("🚀 ЭТАП 2: ОБУЧЕНИЕ Text-JEPA")
    print("=" * 60)

    # Валидация конфигурации
    validate_config(config)

    device = torch.device("cpu")
    print(f"💻 Устройство: CPU ({torch.get_num_threads()} потоков)")

    # Проверяем наличие шардов
    shards_dir = Path(config.shards_dir)
    if not list(shards_dir.glob("embeddings_*.npy")):
        print(f"❌ Шарды не найдены. Сначала запустите --precompute")
        sys.exit(1)

    # Инициализируем модели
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

    # Инициализируем mask token
    mask_token = nn.Parameter(torch.randn(1, 1, config.input_dim, device=device) * 0.02)

    # Оптимизатор (не тренируем target_encoder)
    params = list(context_encoder.parameters()) + list(predictor.parameters()) + [mask_token]
    optimizer = optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_lr_scheduler(optimizer, config.warmup_steps, config.total_steps)

    start_step = 1

    # Восстановление из чекпоинта
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        print(f"🔄 Восстановление из {resume_checkpoint}")
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        context_encoder.load_state_dict(ckpt['context_encoder_state'])
        target_encoder.load_state_dict(ckpt['target_encoder_state'])
        predictor.load_state_dict(ckpt['predictor_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        if 'scheduler_state' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state'])
        if 'mask_token' in ckpt:
            mask_token.data = ckpt['mask_token'].to(device)
        start_step = ckpt['step'] + 1
        print(f"✅ Восстановлены параметры с шага {start_step - 1}")
    else:
        # Инициализируем target_encoder как копию context_encoder
        target_encoder.load_state_dict(context_encoder.state_dict())

    # Замораживаем target_encoder
    target_encoder.eval()
    for p in target_encoder.parameters():
        p.requires_grad = False

    # Загружаем датасеты
    print("📚 Загрузка датасета (mmap mode)...")
    train_dataset = ShardedEmbeddingsDataset(config.shards_dir, config.max_seq_len)
    train_dataloader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_shards, drop_last=True
    )
    eval_dataset = ShardedEmbeddingsDataset(config.shards_dir, config.max_seq_len)
    eval_dataloader = DataLoader(
        eval_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_shards, drop_last=True
    )

    context_encoder.train()
    predictor.train()

    # Переменные для отслеживания
    avg_step_time, alpha = 0.0, 0.05
    step = start_step
    data_iterator = iter(train_dataloader)

    print(f"\n🎯 Старт обучения: step {step} -> {config.total_steps}")
    print("-" * 60)

    while step <= config.total_steps:
        step_start_time = time.time()

        # Загружаем батч
        try:
            x, key_padding_mask = next(data_iterator)
        except StopIteration:
            data_iterator = iter(train_dataloader)
            x, key_padding_mask = next(data_iterator)

        x, key_padding_mask = x.to(device), key_padding_mask.to(device)
        data_time = time.time() - step_start_time

        batch_size, seq_len, _ = x.shape

        # Генерируем маску
        mask = generate_multi_block_mask_gpu(
            batch_size, seq_len, key_padding_mask,
            config.num_mask_blocks, config.block_size_range, device
        )

        x_context = torch.where(mask.unsqueeze(-1), mask_token, x.clone())

        # Forward pass
        optimizer.zero_grad()
        with torch.no_grad():
            target_tokens, _ = target_encoder(x, key_padding_mask)
        context_tokens, context_pooled = context_encoder(x_context, key_padding_mask)

        # Собираем masked позиции
        num_masked_per_seq = mask.sum(dim=1)
        max_masked = num_masked_per_seq.max().item()

        # Пропускаем если нет masked токенов
        if max_masked == 0:
            step += 1
            continue

        masked_positions = torch.zeros(batch_size, max_masked, dtype=torch.long, device=device)
        for b in range(batch_size):
            n = num_masked_per_seq[b].item()
            if n > 0:
                masked_positions[b, :n] = mask[b].nonzero(as_tuple=True)[0]

        valid_target_mask = torch.arange(max_masked, device=device).unsqueeze(0) < num_masked_per_seq.unsqueeze(1)

        # Предсказание
        predicted_tokens = predictor(context_tokens, masked_positions, key_padding_mask)
        target_masked = torch.gather(
            target_tokens, 1,
            masked_positions.unsqueeze(-1).expand(-1, -1, config.embed_dim)
        )

        pred_valid = predicted_tokens[valid_target_mask]
        target_valid = target_masked[valid_target_mask]

        if pred_valid.numel() == 0:
            step += 1
            continue

        # Loss calculation
        mse = F.mse_loss(pred_valid, target_valid)
        var_l = variance_loss(context_pooled, gamma=config.vicreg_gamma) + \
                variance_loss(pred_valid, gamma=config.vicreg_gamma)
        cov_l = covariance_loss(context_pooled) + covariance_loss(pred_valid)

        loss = (config.mse_weight * mse) + (config.var_weight * var_l) + (config.cov_weight * cov_l)

        # Backward pass
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=config.max_grad_norm).item()
        optimizer.step()
        scheduler.step()

        # EMA update
        update_ema(context_encoder, target_encoder, tau=config.ema_tau)

        step_time = time.time() - step_start_time
        avg_step_time = avg_step_time * (1 - alpha) + step_time * alpha
        eta = (config.total_steps - step) * avg_step_time

        # Логирование
        if step % config.log_interval == 0:
            with torch.no_grad():
                current_lr = scheduler.get_last_lr()[0]
                valid_tokens_mask = ~key_padding_mask
                actual_mask_pct = (mask.sum().item() / max(valid_tokens_mask.sum().item(), 1)) * 100

            print(f"\n[{step:05d}/{config.total_steps}] 📊 ETA: {format_time(eta)} | LR: {current_lr:.2e}")
            print(f"  ├─ 📉 Total={loss.item():.4f} | MSE={mse.item():.4f} | Var={var_l.item():.4f} | Cov={cov_l.item():.4f}")
            print(f"  ├─ ⚙️  Grad Norm={grad_norm:.3f} | Масок={actual_mask_pct:.1f}%")
            print(f"  └─ ⏱  Шаг={step_time:.3f}s (Data={data_time:.3f}s)")

        # Эвалуация
        if step % config.eval_interval == 0:
            print("\n🔍 Evaluation...")
            try:
                eval_mse, eval_cos_sim = evaluate(
                    context_encoder, target_encoder, predictor,
                    eval_dataloader, device, config, mask_token, num_batches=20
                )
                print(f"✅ Eval MSE: {eval_mse:.4f} | Cosine Sim: {eval_cos_sim:.4f}\n")
            except Exception as e:
                print(f"⚠️  Eval failed: {e}\n")

        # Сохранение чекпоинта
        if step % config.save_interval == 0 or step == config.total_steps:
            save_checkpoint(step, context_encoder, target_encoder, predictor, optimizer, scheduler, mask_token, config)

        step += 1

    print("\n🎉 Обучение завершено!")
