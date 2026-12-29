"""
VICReg Loss и вспомогательные функции для Text-JEPA
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class VICRegLoss(nn.Module):
    """
    VICReg Loss: Variance-Invariance-Covariance Regularization.
    Предотвращает коллапс представлений в self-supervised learning.
    """
    def __init__(self, mse_weight=10.0, var_weight=1.0, cov_weight=0.1, gamma=1.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.gamma = gamma

    def forward(self, x, y):
        # 1. MSE Loss (Invariance) - предсказание должно совпадать с целью
        mse_loss = F.mse_loss(x, y)
        
        # 2. Variance Loss - каждое измерение должно иметь дисперсию >= gamma
        std_x = torch.sqrt(x.var(dim=0) + 1e-6)
        std_y = torch.sqrt(y.var(dim=0) + 1e-6)
        var_loss = torch.mean(F.relu(self.gamma - std_x)) + torch.mean(F.relu(self.gamma - std_y))
        
        # 3. Covariance Loss - измерения должны быть независимыми
        N, D = x.shape
        x_centered = x - x.mean(dim=0)
        y_centered = y - y.mean(dim=0)
        cov_x = (x_centered.T @ x_centered) / (N - 1)
        cov_y = (y_centered.T @ y_centered) / (N - 1)
        
        # Обнуляем диагональ (дисперсию)
        diag_mask = torch.eye(D, device=x.device, dtype=torch.bool)
        cov_x = cov_x.masked_fill(diag_mask, 0.0)
        cov_y = cov_y.masked_fill(diag_mask, 0.0)
        
        cov_loss = (cov_x.pow(2).sum() + cov_y.pow(2).sum()) / D
        
        # Общий loss
        total_loss = (self.mse_weight * mse_loss + 
                     self.var_weight * var_loss + 
                     self.cov_weight * cov_loss)
        
        return total_loss, mse_loss, var_loss, cov_loss


def compute_mask_indices(shape, key_padding_mask, num_mask_blocks, block_size_range):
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



def update_ema(model, model_ema, tau):
    """
    Обновляет параметры EMA (Exponential Moving Average) модели.
    
    Args:
        model: основная модель
        model_ema: EMA модель
        tau: коэффициент сглаживания (0.99-0.999)
    """
    with torch.no_grad():
        for p, p_ema in zip(model.parameters(), model_ema.parameters()):
            p_ema.data.mul_(tau).add_(p.data, alpha=1 - tau)


# Алиасы для обратной совместимости
apply_random_block_mask = compute_mask_indices


def variance_loss(x, gamma=1.0):
    """VICReg variance hinge on the standard deviation of each dimension."""
    x = x.float()
    if x.size(0) < 2:
        return x.new_zeros(())
    std = torch.sqrt(x.var(dim=0) + 1e-6)
    return F.relu(gamma - std).mean()


def covariance_loss(x):
    """VICReg off-diagonal covariance penalty, normalized by feature dimension."""
    x = x.float()
    n, d = x.shape
    if n < 2:
        return x.new_zeros(())
    xc = x - x.mean(dim=0)
    cov = (xc.T @ xc) / (n - 1)
    eye = torch.eye(d, dtype=torch.bool, device=x.device)
    return cov.pow(2).masked_fill(eye, 0.0).sum() / d


def generate_multi_block_mask_gpu(batch_size, seq_len, key_padding_mask,
                                  num_mask_blocks, block_size_range, device):
    """Return a [B, L] bool mask, leaving padding and one valid token visible."""
    valid = ~key_padding_mask.to(device=device, dtype=torch.bool)
    valid_len = valid.sum(dim=1)
    rank = valid.long().cumsum(dim=1) - 1
    min_r, max_r = block_size_range
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    for _ in range(num_mask_blocks):
        ratio = min_r + (max_r - min_r) * torch.rand(batch_size, device=device)
        block_len = (ratio * valid_len).long().clamp(min=1)
        block_len = torch.minimum(block_len, (valid_len - 1).clamp(min=1))
        max_start = (valid_len - block_len).clamp(min=0)
        start = torch.minimum(
            (torch.rand(batch_size, device=device) * (max_start + 1)).long(),
            max_start
        )
        in_block = (
            (rank >= start.unsqueeze(1))
            & (rank < (start + block_len).unsqueeze(1))
        )
        mask |= valid & in_block
    full = (mask.sum(dim=1) >= valid_len) & (valid_len > 1)
    mask &= ~(full.unsqueeze(1) & valid & (rank == 0))
    mask &= (valid_len > 1).unsqueeze(1)
    return mask
