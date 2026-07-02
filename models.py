import torch
import torch.nn as nn


class TextJEPAEncoder(nn.Module):
    """
    JEPA Encoder для текстовых embeddings.
    Преобразует BGE embeddings через Transformer слои.
    
    Args:
        input_dim: размерность входных embeddings (384 для BGE-small)
        hidden_dim: размерность скрытого слоя
        embed_dim: размерность output embeddings (для pooled repr)
        num_layers: количество Transformer слоёв
        nhead: количество attention heads
        max_seq_len: максимальная длина последовательности
    """
    def __init__(self, input_dim, hidden_dim, embed_dim, num_layers, nhead, max_seq_len):
        super().__init__()

        # Валидация параметров
        if input_dim <= 0 or hidden_dim <= 0 or embed_dim <= 0:
            raise ValueError("Размерности должны быть > 0")
        if num_layers <= 0:
            raise ValueError("num_layers должен быть > 0")
        if nhead <= 0 or hidden_dim % nhead != 0:
            raise ValueError(f"nhead должен делить hidden_dim ({hidden_dim})")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len должен быть > 0")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # Проекция входных embeddings
        self.proj_in = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Позиционные embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(0.1)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Проекция output embeddings
        self.proj_out = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        self._init_weights()

    def _init_weights(self):
        """Инициализирует веса модели."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x, key_padding_mask=None):
        """
        Args:
            x: (batch_size, seq_len, input_dim)
            key_padding_mask: (batch_size, seq_len), True = padding
        
        Returns:
            token_repr: (batch_size, seq_len, embed_dim) - token-level representations
            pooled_repr: (batch_size, embed_dim) - pooled representation (masked mean)
        """
        # Проекция входа
        x = self.proj_in(x)  # (batch_size, seq_len, hidden_dim)

        # Добавляем позиционные embeddings
        seq_len = x.size(1)
        x = x + self.pos_embed[:, :seq_len, :]
        x = self.pos_drop(x)

        # Transformer encoder
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        # Output projection
        token_repr = self.proj_out(x)  # (batch_size, seq_len, embed_dim)

        # Pooling: masked mean по валидным токенам
        if key_padding_mask is not None:
            # Создаём маску для умножения (True -> 0, False -> 1)
            valid_mask = (~key_padding_mask).unsqueeze(-1).float()  # (batch_size, seq_len, 1)
            pooled_repr = (token_repr * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1e-9)
        else:
            # Обычное среднее по всем токенам
            pooled_repr = token_repr.mean(dim=1)

        return token_repr, pooled_repr


class JEPAPredictor(nn.Module):
    """
    Predictor сетка для JEPA.
    Предсказывает токены в masked позициях используя context.
    
    Args:
        embed_dim: размерность embeddings
        max_seq_len: максимальная длина последовательности
        hidden_dim: размерность FFN слоя
        nhead: количество attention heads
    """
    def __init__(self, embed_dim, max_seq_len, hidden_dim, nhead=4):
        super().__init__()

        # Валидация параметров
        if embed_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Размерности должны быть > 0")
        if nhead <= 0 or embed_dim % nhead != 0:
            raise ValueError(f"nhead должен делить embed_dim ({embed_dim})")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len должен быть > 0")

        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # Позиционные embeddings для masked позиций
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)

        # Cross-attention: queries = masked positions, keys/values = context
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=nhead,
            batch_first=True,
            dropout=0.1
        )

        self.norm1 = nn.LayerNorm(embed_dim)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embed_dim)
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        """Инициализирует веса модели."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.pos_embed.weight, std=0.02)

    def forward(self, context_tokens, masked_positions, key_padding_mask=None):
        """
        Args:
            context_tokens: (batch_size, seq_len, embed_dim) - embeddings видимых токенов
            masked_positions: (batch_size, num_masked) - индексы masked позиций
            key_padding_mask: (batch_size, seq_len), True = padding
        
        Returns:
            (batch_size, num_masked, embed_dim) - предсказанные embeddings для masked позиций
        """
        # Берём позиционные embeddings для masked позиций
        queries = self.pos_embed(masked_positions)  # (batch_size, num_masked, embed_dim)

        # Cross-attention
        attn_out, _ = self.cross_attn(
            query=queries,
            key=context_tokens,
            value=context_tokens,
            key_padding_mask=key_padding_mask
        )  # (batch_size, num_masked, embed_dim)

        # Residual + LayerNorm
        x = self.norm1(queries + attn_out)

        # FFN
        ffn_out = self.ffn(x)

        # Residual + LayerNorm
        return self.norm2(x + ffn_out)
