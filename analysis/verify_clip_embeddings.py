"""
P2 sanity check for clip_embeddings.npy + clip_metadata.csv.

Checks:
  1. Shape, dtype, no NaN/Inf, embedding L2-norm distribution.
  2. Row alignment: metadata.csv index matches .npy row order.
  3. Quick separability: 5-fold logistic regression on raw embeddings.
     If accuracy is well above color baseline (~65%), CLIP captures
     subculture signal — P4 will land. If near chance, something's wrong.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]
EMB_PATH = REPO_ROOT / "data" / "clip_embeddings.npy"
META_PATH = REPO_ROOT / "data" / "clip_metadata.csv"


def main() -> None:
    emb = np.load(EMB_PATH)
    print(f"[shape] {emb.shape}  dtype={emb.dtype}")
    assert emb.shape == (2610, 768), f"unexpected shape {emb.shape}"
    assert emb.dtype == np.float32

    print(f"[nan/inf] nan={np.isnan(emb).any()}  inf={np.isinf(emb).any()}")
    assert not np.isnan(emb).any() and not np.isinf(emb).any()

    norms = np.linalg.norm(emb, axis=1)
    print(f"[norms] min={norms.min():.2f}  mean={norms.mean():.2f}  "
          f"median={np.median(norms):.2f}  max={norms.max():.2f}  std={norms.std():.2f}")

    with META_PATH.open() as f:
        rows = list(csv.DictReader(f))
    print(f"[meta] rows={len(rows)}")
    assert len(rows) == emb.shape[0]
    assert [int(r["index"]) for r in rows] == list(range(len(rows))), "index column not 0..N-1"

    labels = np.array([r["subculture"] for r in rows])
    uniq, counts = np.unique(labels, return_counts=True)
    print(f"[classes] {dict(zip(uniq, counts.tolist()))}")

    print("\n[probe] 5-fold logistic regression on raw CLIP embeddings (standardized)...")
    pipeline_X = StandardScaler().fit_transform(emb)
    clf = LogisticRegression(max_iter=2000, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, pipeline_X, labels, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"[probe] per-fold accuracy: {[f'{s:.4f}' for s in scores]}")
    print(f"[probe] mean={scores.mean():.4f}  std={scores.std():.4f}")
    print(f"[probe] vs chance (16.7%): {scores.mean() / (1/6):.2f}x")
    print(f"[probe] vs color RF (65.3%): {scores.mean() / 0.653:.2f}x")


if __name__ == "__main__":
    main()
