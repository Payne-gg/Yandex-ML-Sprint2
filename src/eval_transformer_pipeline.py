import logging

from rouge_score import rouge_scorer
from transformers import pipeline as hf_pipeline
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


def load_generator(model_name: str = "distilgpt2", device: int = -1):
    """Загружает text-generation pipeline."""
    generator = hf_pipeline(
        "text-generation",
        model=model_name,
        device=device,
    )
    return generator


def _split_text(text: str, ratio: float = 0.75) -> tuple[str, str]:
    """Делит текст на префикс (3/4) и таргет (1/4) по словам."""
    words = text.split()
    split_idx = max(1, int(len(words) * ratio))
    prefix = " ".join(words[:split_idx])
    target = " ".join(words[split_idx:])
    return prefix, target


def evaluate_transformer_rouge(
    generator,
    texts: list[str],
    num_samples: int = 500,
    do_sample: bool = True,
    top_k: int = 50,
    temperature: float = 0.7,
) -> dict:
    """
    Считает ROUGE-1 и ROUGE-2 для трансформера (distilgpt2).
    Аналогично LSTM: 3/4 текста как input, генерация оставшейся 1/4.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=True)

    r1_scores = []
    r2_scores = []
    examples = []

    samples = [t for t in texts[:num_samples] if len(t.split()) >= 4]

    tokenizer = generator.tokenizer

    for text in tqdm(samples, desc="Transformer eval"):
        prefix, target = _split_text(text)
        if not target.strip():
            continue

        target_token_count = len(tokenizer.encode(target))

        try:
            result = generator(
                prefix,
                max_new_tokens=target_token_count,
                do_sample=do_sample,
                top_k=top_k,
                temperature=temperature,
                repetition_penalty=1.2,
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id,
            )
            full_text = result[0]["generated_text"]
            generated = full_text[len(prefix):].strip()
        except Exception as e:
            log.warning("Ошибка генерации: %s", e)
            generated = ""

        if not generated:
            generated = "<empty>"

        scores = scorer.score(target, generated)
        r1_scores.append(scores["rouge1"].fmeasure)
        r2_scores.append(scores["rouge2"].fmeasure)

        if len(examples) < 10:
            examples.append({
                "prefix": prefix,
                "target": target,
                "generated": generated,
            })

    avg_r1 = sum(r1_scores) / max(len(r1_scores), 1)
    avg_r2 = sum(r2_scores) / max(len(r2_scores), 1)

    log.info("Transformer ROUGE-1: %.4f | ROUGE-2: %.4f (%d samples)", avg_r1, avg_r2, len(r1_scores))

    return {
        "rouge1": avg_r1,
        "rouge2": avg_r2,
        "num_evaluated": len(r1_scores),
        "examples": examples,
    }


def show_examples(examples: list[dict], n: int = 5) -> None:
    """Выводит примеры предсказаний трансформера."""
    for i, ex in enumerate(examples[:n]):
        print(f"\n--- Пример {i + 1} ---")
        print(f"  Префикс:       {ex['prefix']}")
        print(f"  Ожидалось:     {ex['target']}")
        print(f"  Сгенерировано: {ex['generated']}")
