"""The simple opponent: word counts plus logistic regression. If fine-tuning can't beat this, it isn't worth it.

    python -m train.baseline
"""
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from .data import load, save_result


def main() -> None:
    train, val, test, _ = load()
    fit = lambda c: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(alpha=1 / c, max_iter=2000)).fit(*zip(*train))
    models = {c: fit(c) for c in (3, 10, 30)}
    best = max(models, key=lambda c: models[c].score(*zip(*val)))        # chosen on the validation set only
    start = time.perf_counter()
    guess = models[best].predict([t for t, _ in test])
    ms = (time.perf_counter() - start) / len(test) * 1000
    truth = [y for _, y in test]
    save_result("tfidf_logistic_regression", {"accuracy": round(accuracy_score(truth, guess), 4), "macro_f1": round(f1_score(truth, guess, average="macro"), 4),
                                              "ms_per_message": round(ms, 3), "C": best, "train_rows": len(train)})


if __name__ == "__main__":
    main()
