import re
import html
import json
import logging
from pathlib import Path
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, EOS_TOKEN]


def clean_text(text: str) -> str:
    """Очистка одного текста: lowercase, удаление URL/упоминаний/спецсимволов."""
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z0-9\s'.!?,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_clean_dataset(raw_path: str, output_path: str, min_words: int = 3) -> pd.DataFrame:
    """Читает сырой датасет, чистит тексты, фильтрует короткие."""
    log.info("Загрузка сырого датасета из %s ...", raw_path)
    texts = Path(raw_path).read_text(encoding="utf-8", errors="replace").splitlines()
    log.info("Прочитано строк: %d", len(texts))

    cleaned = []
    for t in texts:
        c = clean_text(t)
        if len(c.split()) >= min_words:
            cleaned.append(c)

    log.info("После очистки и фильтрации: %d текстов", len(cleaned))
    df = pd.DataFrame({"text": cleaned})
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info("Сохранено в %s", output_path)
    return df


def split_dataset(
    processed_path: str,
    train_path: str,
    val_path: str,
    test_path: str,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разбивает датасет на train/val/test и сохраняет CSV."""
    df = pd.read_csv(processed_path)
    train_df, temp_df = train_test_split(
        df, test_size=val_size + test_size, random_state=random_state
    )
    relative_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test, random_state=random_state
    )

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    log.info("Train: %d | Val: %d | Test: %d", len(train_df), len(val_df), len(test_df))
    return train_df, val_df, test_df


def build_vocab(texts: list[str], min_freq: int = 2) -> dict:
    """Строит словарь word2idx/idx2word по списку текстов."""
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(t.split())

    word2idx: dict[str, int] = {}
    for i, tok in enumerate(SPECIAL_TOKENS):
        word2idx[tok] = i

    idx = len(SPECIAL_TOKENS)
    for word, freq in counter.most_common():
        if freq >= min_freq:
            word2idx[word] = idx
            idx += 1

    idx2word = {v: k for k, v in word2idx.items()}
    log.info("Размер словаря: %d (min_freq=%d)", len(word2idx), min_freq)
    return {"word2idx": word2idx, "idx2word": idx2word}


def save_vocab(vocab: dict, path: str) -> None:
    idx2word_str = {str(k): v for k, v in vocab["idx2word"].items()}
    data = {"word2idx": vocab["word2idx"], "idx2word": idx2word_str}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Словарь сохранён в %s", path)


def load_vocab(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    word2idx = data["word2idx"]
    idx2word = {int(k): v for k, v in data["idx2word"].items()}
    return {"word2idx": word2idx, "idx2word": idx2word}


def encode_text(text: str, word2idx: dict[str, int], max_len: int) -> list[int]:
    """Кодирует текст в список индексов, обрезая/дополняя до max_len."""
    tokens = text.split()[:max_len - 1] + [EOS_TOKEN]
    unk_id = word2idx[UNK_TOKEN]
    return [word2idx.get(w, unk_id) for w in tokens]


def decode_ids(ids: list[int], idx2word: dict[int, str]) -> str:
    """Декодирует список индексов обратно в текст."""
    words = []
    for i in ids:
        w = idx2word.get(i, UNK_TOKEN)
        if w == EOS_TOKEN:
            break
        if w == PAD_TOKEN:
            continue
        words.append(w)
    return " ".join(words)
