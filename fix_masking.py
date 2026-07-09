import re

# 1. Исправляем losses.py (генерация фиксированного числа масок)
with open('losses.py', 'r') as f:
    losses_content = f.read()

new_compute_mask = '''def compute_mask_indices(shape, key_padding_mask, num_mask_blocks, block_size_range):
    """
    Генерирует индексы замаскированных токенов фиксированного размера для батча.
    Возвращает:
        masked_indices: [batch_size, num_masked] - LongTensor индексов
        mask_bool: [batch_size, seq_len] - булева маска для context encoder
    """
    batch_size, seq_len = shape
    
    min_ratio, max_ratio = block_size_range
    block_size = int(np.random.uniform(min_ratio, max_ratio) * seq_len)
    block_size = max(1, block_size)
    num_masked = num_mask_blocks * block_size
    num_masked = min(num_masked, seq_len - 1)
    
    masked_indices = torch.zeros(batch_size, num_masked, dtype=torch.long, device=key_padding_mask.device)
    mask_bool = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=key_padding_mask.device)
    
    for b in range(batch_size):
        valid_positions = torch.where(~key_padding_mask[b])[0]
        
        if len(valid_positions) <= 1:
            chosen = valid_positions[:num_masked]
            if len(chosen) < num_masked:
                padding = torch.zeros(num_masked - len(chosen), dtype=torch.long, device=key_padding_mask.device)
                chosen = torch.cat([chosen, padding])
        else:
            chosen = []
            available = valid_positions.tolist()
            for _ in range(num_mask_blocks):
                if len(available) < block_size:
                    chosen.extend(available)
                    break
                max_start = len(available) - block_size
                start_idx = np.random.randint(0, max_start + 1)
                block = available[start_idx:start_idx+block_size]
                chosen.extend(block)
                available = available[:start_idx] + available[start_idx+block_size:]
            
            if len(chosen) < num_masked:
                chosen.extend([0] * (num_masked - len(chosen)))
            
            chosen = torch.tensor(chosen[:num_masked], dtype=torch.long, device=key_padding_mask.device)
            
        masked_indices[b] = chosen
        mask_bool[b, chosen] = True
        
    return masked_indices, mask_bool
'''

pattern = r'def compute_mask_indices\(.*?\n(?:.*\n)*?    return mask_indices\n'
losses_content = re.sub(pattern, new_compute_mask + '\n', losses_content)
with open('losses.py', 'w') as f:
    f.write(losses_content)


# 2. Исправляем train_streaming.py (использование новых масок)
with open('train_streaming.py', 'r') as f:
    train_content = f.read()

old_train_block = """        # Генерация масок
        batch_size, seq_len, _ = x.shape
        mask_indices = compute_mask_indices(
            (batch_size, seq_len),
            key_padding_mask,
            config.num_mask_blocks,
            config.block_size_range
        )
        mask_indices = mask_indices.to(DEVICE, non_blocking=True)
        
        # Замаскированный вход для context encoder
        x_masked = x.clone()
        mask_token_expanded = mask_token.expand(batch_size, seq_len, -1)
        x_masked[mask_indices] = mask_token_expanded[mask_indices]
        
        step_start = time.time()
        data_time_acc += step_start - data_start
        
        # Forward pass
        with torch.no_grad():
            _, target_repr = target_encoder(x, key_padding_mask)
        
        context_repr, _ = encoder(x_masked, key_padding_mask)
        
        # 1. Преобразуем булеву маску в индексы позиций (LongTensor)
        positions = torch.arange(seq_len, device=mask_indices.device).unsqueeze(0).expand(batch_size, -1)
        masked_positions = positions[mask_indices].view(batch_size, -1)
        
        # 2. Предиктор выдает предсказания только для замаскированных позиций
        predicted_repr = predictor(context_repr, masked_positions)
        
        # 3. Target и предсказания для замаскированных позиций (приводим к виду [N, D] для VICReg)
        target_masked = target_repr[mask_indices]
        predicted_masked = predicted_repr.view(-1, predicted_repr.size(-1))"""

new_train_block = """        # Генерация масок
        batch_size, seq_len, _ = x.shape
        masked_indices, mask_bool = compute_mask_indices(
            (batch_size, seq_len),
            key_padding_mask,
            config.num_mask_blocks,
            config.block_size_range
        )
        masked_indices = masked_indices.to(DEVICE, non_blocking=True)
        mask_bool = mask_bool.to(DEVICE, non_blocking=True)
        
        # Замаскированный вход для context encoder
        x_masked = x.clone()
        mask_token_expanded = mask_token.expand(batch_size, seq_len, -1)
        x_masked[mask_bool] = mask_token_expanded[mask_bool]
        
        step_start = time.time()
        data_time_acc += step_start - data_start
        
        # Forward pass
        with torch.no_grad():
            _, target_repr = target_encoder(x, key_padding_mask)
        
        context_repr, _ = encoder(x_masked, key_padding_mask)
        
        # Предиктор получает фиксированные индексы [batch_size, num_masked]
        predicted_repr = predictor(context_repr, masked_indices)
        
        # Собираем target для тех же индексов через gather
        target_masked = target_repr.gather(1, masked_indices.unsqueeze(-1).expand(-1, -1, target_repr.size(-1)))
        
        # Приводим к виду [N, D] для VICReg
        target_masked = target_masked.reshape(-1, target_repr.size(-1))
        predicted_masked = predicted_repr.reshape(-1, predicted_repr.size(-1))"""

train_content = train_content.replace(old_train_block, new_train_block)

# Исправляем логирование процента масок
train_content = train_content.replace(
    "mask_pct = mask_indices.float().mean().item() * 100",
    "mask_pct = mask_bool.float().mean().item() * 100"
)

with open('train_streaming.py', 'w') as f:
    f.write(train_content)

print("✅ Файлы losses.py и train_streaming.py успешно обновлены!")
