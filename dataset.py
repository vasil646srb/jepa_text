import numpy as np
import torch
import bisect
from pathlib import Path
from torch.utils.data import Dataset


class ShardedEmbeddingsDataset(Dataset):
    def __init__(self, shards_dir, max_seq_len):
        self.max_seq_len = max_seq_len
        self.shards_dir = Path(shards_dir)

        self.emb_files = sorted(self.shards_dir.glob("embeddings_*.npy"))
        self.mask_files = sorted(self.shards_dir.glob("masks_*.npy"))

        if not self.emb_files:
            raise FileNotFoundError(f"Shards не найдены в {shards_dir}. Запустите с флагом --precompute")

        self.emb_arrays = [np.load(f, mmap_mode='r') for f in self.emb_files]
        self.mask_arrays = [np.load(f, mmap_mode='r') for f in self.mask_files]

        # Создаём offsets для каждого shard
        self.offsets = [0]
        for arr in self.emb_arrays:
            self.offsets.append(self.offsets[-1] + len(arr))
        self.total_len = self.offsets[-1]

        print(f"✅ Dataset загружен: {self.total_len} примеров из {len(self.emb_files)} shards")
        print(f"   Offsets: {self.offsets}")

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        """
        Получить элемент по индексу.
        Использует bisect для O(log N) поиска нужного shard.
        """
        if idx < 0 or idx >= self.total_len:
            raise IndexError(f"Index {idx} out of range [0, {self.total_len})")

        # bisect_right возвращает позицию, где нужно вставить idx чтобы offsets был отсортирован
        # Вычитаем 1, чтобы получить индекс shard'а
        shard_idx = bisect.bisect_right(self.offsets, idx) - 1

        # Гарантируем, что shard_idx валидный
        shard_idx = max(0, min(shard_idx, len(self.emb_arrays) - 1))

        local_idx = idx - self.offsets[shard_idx]

        # Безопасная загрузка через numpy array()
        emb = torch.from_numpy(np.array(self.emb_arrays[shard_idx][local_idx], copy=True))
        mask = torch.from_numpy(np.array(self.mask_arrays[shard_idx][local_idx], copy=True))

        return emb, mask


def collate_shards(batch):
    """
    Collate функция для DataLoader.
    Объединяет batch в тензоры.
    """
    embeddings, masks = zip(*batch)
    embeddings = torch.stack(embeddings)
    masks = torch.stack(masks)
    return embeddings, masks
