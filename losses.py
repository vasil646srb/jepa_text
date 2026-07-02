import torch
import torch.nn.functional as F


def variance_loss(x, gamma=1.0, eps=1e-4):
    """
    VICReg variance loss: штрафует за низкую дисперсию.
    Предотвращает collapse представлений.
    """
    std = torch.sqrt(x.var(dim=0) + eps)
    return torch.mean(F.relu(gamma - std))


def covariance_loss(x):
    """
    VICReg covariance loss: штрафует за корреляции между компонентами.
    Дополняет variance loss для декоррелирования признаков.
    """
    num_features = x.size(-1)
    batch_size = x.size(0)

    if batch_size < 2:
        return torch.tensor(0.0, device=x.device, dtype=x.dtype)

    x_centered = x - x.mean(dim=0)
    cov = (x_centered.T @ x_centered) / (batch_size - 1)

    # Обнуляем диагональ (дисперсии), штрафуем только off-diagonal элементы
    diag = torch.eye(num_features, device=x.device, dtype=x.dtype)
    cov_off_diag = cov * (1 - diag)

    return cov_off_diag.pow(2).sum() / num_features


def update_ema(context_encoder, target_encoder, tau=0.996):
    """
    Обновляет параметры target encoder используя EMA.
    target = tau * target + (1 - tau) * context
    """
    with torch.no_grad():
        for param_c, param_t in zip(context_encoder.parameters(), target_encoder.parameters()):
            param_t.data.mul_(tau).add_(param_c.data, alpha=1.0 - tau)


def generate_multi_block_mask_gpu(
    batch_size, seq_len, key_padding_mask, 
    num_blocks, block_size_range, device,
    min_block_size=3
):
    """
    Генерирует multi-block mask для JEPA.
    
    Args:
        batch_size: размер batch'а
        seq_len: длина последовательности
        key_padding_mask: маска padding'а (True = padding)
        num_blocks: количество блоков для маскирования
        block_size_range: кортеж (min_ratio, max_ratio) для размера блока
        device: torch device
        min_block_size: минимальный размер блока (избегаем пустых блоков)
    
    Returns:
        combined_mask: булев тензор (batch_size, seq_len), True = masked
    """
    # Вычисляем валидные позиции (не padding)
    valid_mask = ~key_padding_mask  # (batch_size, seq_len)
    valid_lengths = valid_mask.sum(dim=1).float()  # (batch_size,)

    # Безопасная длина для расчёта блоков (минимум min_block_size)
    valid_lengths_safe = valid_lengths.clone()
    valid_lengths_safe[valid_lengths < min_block_size * 2] = 0.0

    # Сэмплируем случайные размеры блоков в диапазоне [min_ratio, max_ratio]
    ratios = torch.rand(batch_size, num_blocks, device=device) * \
             (block_size_range[1] - block_size_range[0]) + block_size_range[0]

    # Вычисляем размеры блоков, гарантируем минимум
    block_sizes = torch.clamp(
        (valid_lengths_safe.unsqueeze(1) * ratios).long(),
        min=min_block_size
    )

    # Вычисляем максимальные стартовые позиции
    # (чтобы блок не выходил за пределы валидной части)
    max_starts = (valid_lengths_safe.unsqueeze(1) - block_sizes).clamp(min=0)

    # Сэмплируем стартовые позиции случайно
    # Обеспечиваем, чтобы start был в диапазоне [0, max_start]
    starts = torch.minimum(
        (torch.rand(batch_size, num_blocks, device=device) * (max_starts.float() + 1)).long(),
        max_starts.long()
    )

    # Создаём маску для каждого блока
    positions = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    starts_exp = starts.unsqueeze(-1)  # (batch_size, num_blocks, 1)
    block_sizes_exp = block_sizes.unsqueeze(-1)  # (batch_size, num_blocks, 1)

    # Проверяем, попадает ли каждая позиция в один из блоков
    block_masks = (positions >= starts_exp) & (positions < (starts_exp + block_sizes_exp))
    
    # Объединяем маски блоков (если позиция в любом блоке, то masked)
    combined_mask = block_masks.any(dim=1)  # (batch_size, seq_len)

    # Финальная маска: пересекаем с valid_mask (не маскируем padding)
    final_mask = combined_mask & valid_mask

    return final_mask
