import argparse
import csv
import json
import math
import os
import re
import tempfile
import zlib
from collections import Counter
from functools import lru_cache
from itertools import islice
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
SENTENCE = re.compile(r'(?<=[.!?…])\s+')
MARKS = ('**', '#', '*', '•', '|', '  ', '://', '@', '/', '\\', '[', ']', '{', '}', '<', '>',
         '»', '«', '"', '“', "'", '’', '—', '–', '-', '!', '?', ':', ';', ',', '.', '...', '(', ')', '%', '©')
LINE_PATTERNS = (
    r'^#{1,6}\s', r'^\s*[-*•]\s', r'^\s*\d+[.)]\s', r'^\s*\w+\s*:',
    r'[.!?…]["»”)]?$', r'[,;:]$', r'^\s*[>\[]', r'^\W+$', r'^\s*[A-ZА-Я]',
)
PATTERNS = tuple(re.compile(p) for p in LINE_PATTERNS)


def clean(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
    if len(text) > 18000:
        mid = len(text) // 2
        parts = [text[:8000], text[mid - 2000:mid + 2000], text[-6000:]]
        text = '\n'.join(parts)
    return text


def summarize(values):
    if not len(values):
        return [0.] * 5
    arr = np.asarray(values)
    q10, q50, q90 = np.quantile(arr, [0.1, 0.5, 0.9])
    return [arr.mean(), arr.std(), q10, q50, q90]


def style(text):
    text = clean(text)
    words = WORD.findall(text)
    lower_words = [word.casefold() for word in words]
    counts = Counter(lower_words)
    word_count = max(len(words), 1)
    char_count = max(len(text), 1)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_lengths = [len(line) for line in lines]
    line_count = max(1, len(lines))
    encoded = text.encode()
    byte_count = max(len(encoded), 1)
    sentences = SENTENCE.split(text)

    out = [
        math.log1p(char_count),
        math.log1p(word_count),
        len(zlib.compress(encoded)) / byte_count,
        len(counts) / word_count,
        len(set(zip(lower_words, lower_words[1:]))) / word_count,
        sum(count == 1 for count in counts.values()) / word_count,
        sum((count / word_count) ** 2 for count in counts.values()),
        len(set(lines)) / line_count,
        text.count('\n') / char_count,
        text.count('\n\n') / char_count,
        len(sentences) / word_count,
        line_count / word_count,
        sum(len(word) for word in words) / char_count,
    ]
    for check in (str.isupper, str.istitle, str.isdigit):
        out.append(sum(map(check, words)) / word_count)
    for check in (str.isupper, str.isdigit, str.isspace, str.isalpha):
        out.append(sum(map(check, text)) / char_count)
    for limit in (1, 2, 4, 8, 12):
        out.append(sum(len(word) <= limit for word in words) / word_count)
    for limit in (15, 40, 80, 160, 320):
        out.append(sum(length <= limit for length in line_lengths) / line_count)
    out.extend(text.count(mark) / char_count for mark in MARKS)
    for pattern in PATTERNS:
        out.append(sum(bool(pattern.search(line)) for line in lines) / line_count)

    paragraphs = re.split(r'\n\s*\n', text)
    out.extend(summarize(line_lengths))
    out.extend(summarize([len(sentence) for sentence in sentences]))
    out.extend(summarize([len(word) for word in words]))
    out.extend(summarize([len(block) for block in paragraphs]))

    top_freqs = [count / word_count for _, count in counts.most_common(5)]
    out.extend(top_freqs + [0.] * (5 - len(top_freqs)))
    return out


def features(texts):
    return np.asarray([style(text) for text in texts], dtype=np.float32)


def lexical(text):
    return ' '.join(clean(text).split())


def char_matrix(texts):
    vectorizer = HashingVectorizer(
        analyzer='char',
        ngram_range=(3, 5),
        binary=True,
        n_features=2**18,
        alternate_sign=False,
        norm='l2',
        dtype=np.float32,
    )
    return vectorizer.transform(texts)


BASE = 'intfloat/multilingual-e5-small'
REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'


@lru_cache(maxsize=1)
def load_encoder(path=Path(__file__).parent / 'weights' / 'e5', device='cpu'):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
    return tokenizer, model


def encode(texts, tokenizer, model):
    import torch

    rows = []
    with torch.inference_mode():
        for start in range(0, len(texts), 24):
            batch = [text.strip()[:6000] for text in texts[start:start + 24]]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=192,
                return_tensors='pt',
            ).to(model.device)
            states = model(**encoded, output_hidden_states=True).hidden_states
            mask = encoded.attention_mask.unsqueeze(-1)
            token_counts = mask.sum(1)
            pools = []
            for layer_idx in (2, 6, 12):
                hidden = states[layer_idx]
                mean = (hidden * mask).sum(1) / token_counts
                variance = ((hidden - mean[:, None]).square() * mask).sum(1) / token_counts
                pools.extend([mean, variance.sqrt()])
            rows.append(torch.cat(pools, dim=1).cpu().numpy())
    return np.vstack(rows)


def scores(model, texts, device='cpu'):
    style_score = model['style'].predict(
        features(texts), prediction_type='RawFormulaVal', thread_count=2
    )
    clean_texts = [lexical(text) for text in texts]
    word_score = model['lexical'].decision_function(clean_texts)
    mixed = model['mix'] * style_score + (1 - model['mix']) * word_score
    char_weight = model.get('char_weight', 0)
    if char_weight:
        char_score = model['char'].decision_function(char_matrix(clean_texts))
        mixed = (1 - char_weight) * mixed + char_weight * char_score
    encoder_weight = model.get('encoder_weight', 0)
    if encoder_weight:
        tokenizer, encoder_model = load_encoder(device=device)
        embeddings = encode(list(texts), tokenizer, encoder_model)
        encoder_score = model['encoder'].decision_function(embeddings)
        mixed = (1 - encoder_weight) * mixed + encoder_weight * encoder_score
    return mixed


def records(path):
    if Path(path).suffix.lower() == '.parquet':
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=64, columns=['id', 'text']):
            yield from batch.to_pylist()
    else:
        with open(path, encoding='utf-8') as source:
            for line in source:
                yield json.loads(line)


def predict(model_path, input_path, output_path, device='cpu'):
    model = joblib.load(model_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', newline='', dir=output.parent, delete=False
    ) as target:
        try:
            writer = csv.writer(target)
            writer.writerow(['id', 'score', 'pred'])
            rows = records(input_path)
            while batch := list(islice(rows, 64)):
                batch_texts = [row['text'] for row in batch]
                batch_scores = scores(model, batch_texts, device=device)
                for row, score in zip(batch, batch_scores):
                    pred = int(score >= model['threshold'])
                    writer.writerow((row['id'], float(score), pred))
        except BaseException:
            os.unlink(target.name)
            raise
    os.replace(target.name, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default=Path(__file__).parent / 'weights' / 'detector.joblib')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    predict(args.model, args.input, args.output, args.device)
