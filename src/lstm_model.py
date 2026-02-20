import torch
import torch.nn as nn


class LSTMLanguageModel(nn.Module):
    """Языковая модель на основе LSTM для предсказания следующего токена."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        x: (batch, seq_len) — входные индексы токенов.
        Возвращает logits (batch, seq_len, vocab_size) и hidden state.
        """
        emb = self.embedding(x)                   # (batch, seq_len, embed_dim)
        out, hidden = self.lstm(emb, hidden)       # (batch, seq_len, hidden_dim)
        out = self.dropout(out)
        logits = self.fc(out)                      # (batch, seq_len, vocab_size)
        return logits, hidden

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        max_new_tokens: int = 10,
        temperature: float = 1.0,
        eos_id: int = 2,
    ) -> list[int]:
        """
        Авторегрессионная генерация текста по префиксу.
        prefix_ids: (1, prefix_len) или (prefix_len,) — индексы токенов префикса.
        Возвращает список сгенерированных id (без префикса).
        """
        self.eval()
        if prefix_ids.dim() == 1:
            prefix_ids = prefix_ids.unsqueeze(0)

        generated: list[int] = []
        hidden = None

        logits, hidden = self.forward(prefix_ids, hidden)
        last_logits = logits[:, -1, :] / max(temperature, 1e-8)
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        generated.append(next_id)

        for _ in range(max_new_tokens - 1):
            if next_id == eos_id:
                break
            inp = torch.tensor([[next_id]], device=prefix_ids.device)
            logits, hidden = self.forward(inp, hidden)
            last_logits = logits[:, -1, :] / max(temperature, 1e-8)
            probs = torch.softmax(last_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_id)

        return generated
