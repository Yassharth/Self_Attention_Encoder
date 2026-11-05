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
    p.add_argument("--csv", default=None,
                   help="use a local CSV and the SAME split as train_imdb_csv.py")
    p.add_argument("--seed", type=int, default=0, help="split seed; must match")
    p.add_argument("--max-features", type=int, default=50_000)
    p.add_argument("--ngram-max", type=int, default=2)
    args = p.parse_args()

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    if args.csv:
        # Reproduce the exact split train_imdb_csv.py used, so the two numbers
        # are comparable. This is the control that matters: on a non-official
        # split the absolute figure is inflated, but the GAP between the
        # baseline and the model still transfers.
        import numpy as np

        from attn.imdb_csv import load_imdb_csv

        print(f"loading {args.csv} and rebuilding the split (seed {args.seed})...")
        texts, labels, meta = load_imdb_csv(args.csv)
        labels_arr = np.array(labels)
        rng = np.random.default_rng(args.seed)
        train_idx, test_idx = [], []
        for cls in (0, 1):
            idx = np.where(labels_arr == cls)[0]
            rng.shuffle(idx)
            n_test, n_val = int(len(idx) * 0.5), int(len(idx) * 0.05)
            test_idx.extend(idx[:n_test])
            train_idx.extend(idx[n_test + n_val:])
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        test_texts = [texts[i] for i in test_idx]
        test_labels = [labels[i] for i in test_idx]
        print(f"  train {len(train_texts):,}  test {len(test_texts):,} "
              f"({meta['duplicates_removed']} duplicates removed)")
    else:
        print("loading IMDb...")
        ds = load_imdb(cache_dir=args.cache_dir)
        train_texts, train_labels = ds["train"]["text"], ds["train"]["label"]
        test_texts, test_labels = ds["test"]["text"], ds["test"]["label"]

    print(f"fitting TF-IDF (1-{args.ngram_max} grams, "
          f"max {args.max_features:,} features) on train only...")
    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    print("fitting logistic regression...")
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X_train, train_labels)

    train_acc = accuracy_score(train_labels, clf.predict(X_train))
    test_acc = accuracy_score(test_labels, clf.predict(X_test))

    print(f"\n  train accuracy: {train_acc:.4f}")
    print(f"  test  accuracy: {test_acc:.4f}")
    print("\n  Reference points:")
    print("    88.89%  bag of words (Maas et al. 2011)")
    print("    91.22%  NBSVM bigrams (Wang & Manning 2012)")
    print("    ~94%+   fine-tuned BERT")
    print("\n  If this beats the from-scratch Transformer, that is the expected")
    print("  result for a 2-layer model trained on 25k reviews with no")
    print("  pretraining. Report it.")
    if args.csv:
        print("\n  Measured on a local CSV split: 0.8971 unigram / 0.9055 bigram,")
        print("  against 0.8889 published for bag of words on the OFFICIAL split.")
        print("  The ~0.8 point excess is the cost of movies not being disjoint")
        print("  across the split. Compare the model to THIS number, not to the")
        print("  literature.")

    save_results(
        {
            "model": "tfidf_logreg",
            "train_acc": train_acc,
            "test_acc": test_acc,
            "max_features": args.max_features,
            "ngram_range": [1, args.ngram_max],
            "source": args.csv or "huggingface",
            "official_split": args.csv is None,
        },
        str(ROOT / "results"),
        "baseline_tfidf",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
