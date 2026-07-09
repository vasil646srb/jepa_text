import os
import numpy as np
import torch
from torch.utils.data import Dataset

class ShardedEmbeddingsDataset(Dataset):
    def __init__(self, shard_path, mask_path, max_seq_len=128):
        """
        Загружает один шард эмбеддингов и масок для streaming обучения.
        """
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"Файл шарда не найден: {shard_path}")
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Файл маски не найден: {mask_path}")
            
        # Используем mmap_mode='r' для эффективного чтения с диска без загрузки в RAM
        self.embeddings = np.load(shard_path, mmap_mode='r')
        self.masks = np.load(mask_path, mmap_mode='r')
        
        if len(self.embeddings) != len(self.masks):
            raise ValueError(f"Несоответствие размеров: {len(self.embeddings)} эмбеддингов и {len(self.masks)} масок")
            
        self.max_seq_len = max_seq_len
        
    def __len__(self):
        return len(self.embeddings)
        
    def __getitem__(self, idx):
        emb = self.embeddings[idx]
        mask = self.masks[idx]
        
        # Преобразуем в тензоры
        emb_tensor = torch.tensor(emb, dtype=torch.float32)
        mask_tensor = torch.tensor(mask, dtype=torch.bool)
        
        return emb_tensor, mask_tensor
