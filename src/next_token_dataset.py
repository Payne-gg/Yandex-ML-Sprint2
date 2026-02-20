import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from src.data_utils import encode_text, PAD_TOKEN


class NextTokenDataset(Dataset):
    """
    Датасет для задачи предсказания следующего токена.
    X = input_ids[:-1],  Y = input_ids[1:]  (сдвиг на 1).
    """

    def __init__(self, texts: list[str], word2idx: dict[str, int], max_seq_len: int = 32):
        self.word2idx = word2idx
        self.max_seq_len = max_seq_len
        self.samples: list[list[int]] = []

        for text in texts:
            ids = encode_text(text, word2idx, max_seq_len)
            if len(ids) >= 2:
                self.samples.append(ids)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.samples[idx]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        return x, y


def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Паддинг батча до одинаковой длины."""
    xs, ys = zip(*batch)
    pad_id = 0  # PAD_TOKEN idx
    x_padded = pad_sequence(xs, batch_first=True, padding_value=pad_id)
    y_padded = pad_sequence(ys, batch_first=True, padding_value=pad_id)
    return x_padded, y_padded


def create_dataloaders(
    train_path: str,
    val_path: str,
    test_path: str,
    word2idx: dict[str, int],
    max_seq_len: int = 32,
    batch_size: int = 256,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Создаёт DataLoader-ы для train/val/test."""
    train_texts = pd.read_csv(train_path)["text"].dropna().tolist()
    val_texts = pd.read_csv(val_path)["text"].dropna().tolist()
    test_texts = pd.read_csv(test_path)["text"].dropna().tolist()

    train_ds = NextTokenDataset(train_texts, word2idx, max_seq_len)
    val_ds = NextTokenDataset(val_texts, word2idx, max_seq_len)
    test_ds = NextTokenDataset(test_texts, word2idx, max_seq_len)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader
