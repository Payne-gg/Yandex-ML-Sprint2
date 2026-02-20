import torch
from rouge_score import rouge_scorer

from src.data_utils import decode_ids, encode_text, EOS_TOKEN


def _split_prefix_target(tokens: list[str], ratio: float = 0.75) -> tuple[list[str], list[str]]:
    """Делит список токенов на префикс (3/4) и таргет (1/4)."""
    split_idx = max(1, int(len(tokens) * ratio))
    return tokens[:split_idx], tokens[split_idx:]


def evaluate_rouge(
    model,
    texts: list[str],
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    device: torch.device,
    num_samples: int = 500,
    max_seq_len: int = 32,
) -> dict:
    """
    Считает ROUGE-1 и ROUGE-2 для LSTM модели.
    Подаёт 3/4 текста как prefix, генерирует оставшиеся токены,
    сравнивает с реальной 1/4.
    """
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=True)

    r1_scores = []
    r2_scores = []
    examples = []

    eos_id = word2idx.get(EOS_TOKEN, 2)
    unk_id = word2idx.get("<unk>", 1)

    samples = texts[:num_samples]

    for text in samples:
        tokens = text.split()
        if len(tokens) < 4:
            continue

        prefix_tokens, target_tokens = _split_prefix_target(tokens)
        target_text = " ".join(target_tokens)
        num_to_generate = len(target_tokens)

        prefix_ids = [word2idx.get(w, unk_id) for w in prefix_tokens]
        prefix_tensor = torch.tensor(prefix_ids, dtype=torch.long, device=device)

        generated_ids = model.generate(
            prefix_tensor,
            max_new_tokens=num_to_generate,
            temperature=0.8,
            eos_id=eos_id,
        )
        generated_text = decode_ids(generated_ids, idx2word)

        if not generated_text.strip():
            generated_text = "<empty>"

        scores = scorer.score(target_text, generated_text)
        r1_scores.append(scores["rouge1"].fmeasure)
        r2_scores.append(scores["rouge2"].fmeasure)

        if len(examples) < 10:
            examples.append({
                "prefix": " ".join(prefix_tokens),
                "target": target_text,
                "generated": generated_text,
            })

    avg_r1 = sum(r1_scores) / max(len(r1_scores), 1)
    avg_r2 = sum(r2_scores) / max(len(r2_scores), 1)

    return {
        "rouge1": avg_r1,
        "rouge2": avg_r2,
        "num_evaluated": len(r1_scores),
        "examples": examples,
    }


def show_examples(examples: list[dict], n: int = 5) -> None:
    """Выводит примеры предсказаний."""
    for i, ex in enumerate(examples[:n]):
        print(f"\n--- Пример {i + 1} ---")
        print(f"  Префикс:     {ex['prefix']}")
        print(f"  Ожидалось:   {ex['target']}")
        print(f"  Сгенерировано: {ex['generated']}")
