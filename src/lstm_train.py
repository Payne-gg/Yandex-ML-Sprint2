import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.eval_lstm import evaluate_rouge

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    clip_grad: float = 1.0,
) -> float:
    """Один проход обучения по всему DataLoader."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for x, y in tqdm(dataloader, desc="Train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        logits, _ = model(x)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Считает loss на валидационном/тестовом DataLoader."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Val", leave=False):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total_loss += loss.item()
            num_batches += 1

    return total_loss / max(num_batches, 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_texts: list[str],
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    device: torch.device,
    epochs: int = 15,
    lr: float = 0.001,
    clip_grad: float = 1.0,
    save_path: str = "models/lstm_best.pt",
    eval_samples: int = 500,
    max_seq_len: int = 32,
) -> dict:
    """
    Полный цикл обучения модели с валидацией и ROUGE.
    Возвращает историю метрик.
    """
    pad_idx = word2idx.get("<pad>", 0)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "rouge1": [],
        "rouge2": [],
    }

    best_val_loss = float("inf")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        log.info("=== Эпоха %d/%d ===", epoch, epochs)

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, clip_grad)
        val_loss = validate(model, val_loader, criterion, device)

        rouge_results = evaluate_rouge(
            model, val_texts, word2idx, idx2word, device,
            num_samples=eval_samples, max_seq_len=max_seq_len,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["rouge1"].append(rouge_results["rouge1"])
        history["rouge2"].append(rouge_results["rouge2"])

        log.info(
            "Train Loss: %.4f | Val Loss: %.4f | ROUGE-1: %.4f | ROUGE-2: %.4f",
            train_loss, val_loss, rouge_results["rouge1"], rouge_results["rouge2"],
        )

        if epoch % 3 == 1 or epoch == epochs:
            from src.eval_lstm import show_examples
            show_examples(rouge_results["examples"], n=3)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            log.info("Модель сохранена в %s (val_loss=%.4f)", save_path, val_loss)

    history_path = str(Path(save_path).parent / "training_history.json")
    Path(history_path).write_text(json.dumps(history, indent=2), encoding="utf-8")
    log.info("История обучения сохранена в %s", history_path)

    return history
