with open('train_streaming.py', 'r') as f:
    content = f.read()

old_block = """        context_repr, _ = encoder(x_masked, key_padding_mask)
        predicted_repr = predictor(context_repr, mask_indices)
        
        # Только замаскированные позиции
        target_masked = target_repr[mask_indices]
        predicted_masked = predicted_repr[mask_indices]"""

new_block = """        context_repr, _ = encoder(x_masked, key_padding_mask)
        
        # 1. Преобразуем булеву маску в индексы позиций (LongTensor)
        positions = torch.arange(seq_len, device=mask_indices.device).unsqueeze(0).expand(batch_size, -1)
        masked_positions = positions[mask_indices].view(batch_size, -1)
        
        # 2. Предиктор выдает предсказания только для замаскированных позиций
        predicted_repr = predictor(context_repr, masked_positions)
        
        # 3. Target и предсказания для замаскированных позиций (приводим к виду [N, D] для VICReg)
        target_masked = target_repr[mask_indices]
        predicted_masked = predicted_repr.view(-1, predicted_repr.size(-1))"""

if old_block in content:
    content = content.replace(old_block, new_block)
    with open('train_streaming.py', 'w') as f:
        f.write(content)
    print("✅ Успешно исправлено: mask_indices -> masked_positions")
else:
    print("⚠️ Точный блок не найден. Проверьте файл вручную.")
