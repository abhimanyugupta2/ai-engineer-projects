"""What else was tried to match more questions?   python -m eval.candidates   (about 10 minutes, 800 MB of downloads)

Uses only the choosing half, so the reporting half in eval/run.py stays untouched. For every idea it asks:
how many same-meaning pairs are caught at the best cut-off where at least 92% of reused answers are right, and
how many if only 88% had to be?
None of these second-look models was trained on Quora, as far as their makers say. (all-MiniLM-L6-v2 and the
"paraphrase" models were, so they are left out: their score here would be flattering, not true.)
"""
import json
import re
from pathlib import Path

import numpy as np

from app.cache import plain, same_details
from eval.run import PAIRS, load

HERE, AT_LEAST = Path(__file__).parent, 50
MEANING = ["BAAI/bge-small-en-v1.5", "snowflake/snowflake-arctic-embed-xs", "snowflake/snowflake-arctic-embed-s",
           "jinaai/jina-embeddings-v2-small-en", "ibm-granite/granite-embedding-small-english-r2", "minishlab/potion-base-8M"]
SECOND_LOOK = {"search (ms-marco-MiniLM-L6-v2)": "cross-encoder/ms-marco-MiniLM-L6-v2",
               "similarity (stsb-TinyBERT-L4)": "cross-encoder/stsb-TinyBERT-L4",
               "similarity (stsb-distilroberta-base)": "cross-encoder/stsb-distilroberta-base",
               "logic (nli-MiniLM2-L6-H768)": "cross-encoder/nli-MiniLM2-L6-H768",
               "logic (nli-deberta-v3-xsmall)": "cross-encoder/nli-deberta-v3-xsmall"}


def closeness(model: str, pairs: list[tuple[str, str]]) -> np.ndarray:
    from fastembed import TextEmbedding
    texts = sorted({t for p in pairs for t in p})
    v = np.array(list(TextEmbedding(model, threads=2).embed(texts, batch_size=32)), np.float32)
    v = dict(zip(texts, v / np.linalg.norm(v, axis=1, keepdims=True)))
    return np.array([v[a] @ v[b] for a, b in pairs])


def second_look(repo: str, pairs: list[tuple[str, str]]) -> np.ndarray:
    """A cross-encoder reads both questions together. Returns its mean and its lower score over both orders."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(hf_hub_download(repo, "onnx/model_quint8_avx2.onnx"), options, providers=["CPUExecutionProvider"])
    tokens, wanted = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json")), [i.name for i in model.get_inputs()]
    tokens.no_padding()

    def score(a: str, b: str) -> float:
        e = tokens.encode(a, b)
        parts = {"input_ids": e.ids, "attention_mask": e.attention_mask, "token_type_ids": e.type_ids}
        out = model.run(None, {k: np.array([parts[k]], np.int64) for k in wanted})[0][0]
        return float(out[0] if len(out) == 1 else out[1] - np.logaddexp(out[0], out[2]))      # "b follows from a"

    both = np.array([(score(a, b), score(b, a)) for a, b in pairs])
    return np.c_[both.mean(1), both.min(1)]


def word_facts(a: str, b: str) -> list[float]:
    x, y = (re.findall(r"[a-z0-9]+", plain(t)) for t in (a, b))
    s, t = set(x), set(y)
    return [len(s & t) / max(1, len(s | t)), min(len(s ^ t), 8) / 8, abs(len(x) - len(y)) / max(len(x), len(y), 1), float(x[:1] == y[:1])]


def learned(features: np.ndarray, same: np.ndarray, details: np.ndarray) -> np.ndarray:
    """Logistic regression, scored by 5-fold cross-validation: no pair is judged by a model that learned from it."""
    out, fold = np.zeros(len(same)), np.random.default_rng(0).permutation(len(same)) % 5
    for f in range(5):
        train = (fold != f) & details
        mean, spread = features[train].mean(0), features[train].std(0) + 1e-9
        x, w = np.c_[(features - mean) / spread, np.ones(len(same))], np.zeros(features.shape[1] + 1)
        for _ in range(25):                                    # Newton's method
            p = 1 / (1 + np.exp(-x[train] @ w))
            slope = x[train].T @ (p - same[train]) + w
            w -= np.linalg.solve((x[train].T * (p * (1 - p))) @ x[train] + np.eye(len(w)), slope)
        out[fold == f] = x[fold == f] @ w
    return out


def judge(scores: np.ndarray, same: np.ndarray, details: np.ndarray) -> dict:
    order = np.argsort(-np.where(details, scores, -1e9))[:details.sum()]
    right, n = np.cumsum(same[order]), np.arange(1, details.sum() + 1)
    caught = lambda least: next((round(float(right[i] / same.sum()), 3) for i in reversed(range(AT_LEAST - 1, len(n))) if right[i] / n[i] >= least), 0)
    return {"caught_when_92_right": caught(0.92), "caught_when_88_right": caught(0.88)}


def main() -> None:
    rows = load()[:PAIRS // 2]
    pairs = [(r["question1"], r["question2"]) for r in rows]
    tidy = [(plain(a), plain(b)) for a, b in pairs]
    same, details = np.array([r["label"] for r in rows]), np.array([same_details(a, b) for a, b in pairs])
    result = {}

    def show(name: str, scores: np.ndarray) -> None:
        result[name] = judge(scores, same, details)
        print(name, result[name], flush=True)

    for model in MEANING:
        show(f"meaning: {model}", closeness(model, pairs))
    bge = closeness(MEANING[0], tidy)
    show(f"meaning after clean-up: {MEANING[0]}", bge)
    words = np.array([word_facts(a, b) for a, b in pairs])
    show("learned: meaning + word facts", learned(np.c_[bge, words], same, details))
    looks = {}
    for name, repo in SECOND_LOOK.items():
        looks[name] = second_look(repo, pairs)
        show(f"second look alone: {name}", looks[name][:, 1])
        show(f"learned: meaning + word facts + {name}", learned(np.c_[bge, words, looks[name]], same, details))
    show("learned: everything", learned(np.c_[bge, words, *looks.values()], same, details))
    (HERE / "candidates.json").write_text(json.dumps({"pairs": len(rows), "same_meaning": int(same.sum()), "tried": result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
