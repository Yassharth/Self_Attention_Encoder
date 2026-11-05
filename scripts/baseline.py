#!/usr/bin/env python3
"""TF-IDF + logistic regression baseline on IMDb.

    python scripts/baseline.py

Takes about a minute and will probably beat the from-scratch Transformer. Get
this number early: it calibrates everything that follows, and a project that
reports it honestly is more credible than one that quietly omits it.

Published reference points:
    88.89%  bag of words, Maas et al. 2011 (the original IMDb paper)
    91.22%  NBSVM with bigrams, Wang & Manning 2012
    ~94%+   fine-tuned BERT / RoBERTa
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attn.data import load_imdb  # noqa: E402
from attn.utils import save_results  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--max-features", type=int, default=50_000)
    p.add_argument("--ngram-max", type=int, default=2)
    args = p.parse_args()

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    print("loading IMDb...")
    ds = load_imdb(cache_dir=args.cache_dir)

    print(f"fitting TF-IDF (1-{args.ngram_max} grams, "
          f"max {args.max_features:,} features) on train only...")
    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(ds["train"]["text"])
    X_test = vectorizer.transform(ds["test"]["text"])

    print("fitting logistic regression...")
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X_train, ds["train"]["label"])

    train_acc = accuracy_score(ds["train"]["label"], clf.predict(X_train))
    test_acc = accuracy_score(ds["test"]["label"], clf.predict(X_test))

    print(f"\n  train accuracy: {train_acc:.4f}")
    print(f"  test  accuracy: {test_acc:.4f}")
    print("\n  Reference points:")
    print("    88.89%  bag of words (Maas et al. 2011)")
    print("    91.22%  NBSVM bigrams (Wang & Manning 2012)")
    print("    ~94%+   fine-tuned BERT")
    print("\n  If this beats the from-scratch Transformer, that is the expected")
    print("  result for a 2-layer model trained on 25k reviews with no")
    print("  pretraining. Report it.")

    save_results(
        {
            "model": "tfidf_logreg",
            "train_acc": train_acc,
            "test_acc": test_acc,
            "max_features": args.max_features,
            "ngram_range": [1, args.ngram_max],
        },
        str(ROOT / "results"),
        "baseline_tfidf",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
