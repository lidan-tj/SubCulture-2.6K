"""
P3: LAION-Aesthetics scoring on top of P2 CLIP embeddings.

Pipeline:
  1. Load raw CLIP ViT-L/14 embeddings (data/clip_embeddings.npy from P2).
  2. L2-normalize each row (the predictor was trained on normalized vectors).
  3. Run the LAION-Aesthetics V2 MLP head (sac+logos+ava1-l14-linearMSE).
  4. Save per-image scores + per-subculture descriptive stats.
  5. Run one-way ANOVA + Kruskal-Wallis across subcultures.
     RQ-relevant finding: if subcultures do NOT significantly differ,
     LAION-Aesthetics is blind to the very signal P1/P4 show is real.

"""

from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[1]
EMB_PATH = REPO_ROOT / "data" / "clip_embeddings.npy"
META_PATH = REPO_ROOT / "data" / "clip_metadata.csv"
OUT_SCORES = REPO_ROOT / "data" / "aesthetics_scores.csv"
OUT_BY_SUB = REPO_ROOT / "analysis" / "results" / "aesthetics_by_subculture.csv"
OUT_TESTS = REPO_ROOT / "analysis" / "results" / "aesthetics_statistical_tests.txt"
OUT_FIG = REPO_ROOT / "analysis" / "results" / "figures" / "aesthetics_boxplot.png"

WEIGHTS_DIR = REPO_ROOT / "data" / "models"
WEIGHTS_PATH = WEIGHTS_DIR / "sac+logos+ava1-l14-linearMSE.pth"
WEIGHTS_URL = (
    "https://raw.githubusercontent.com/christophschuhmann/"
    "improved-aesthetic-predictor/main/sac%2Blogos%2Bava1-l14-linearMSE.pth"
)


class AestheticMLP(nn.Module):
    """LAION-Aesthetics V2 head — exact architecture from the official repo
    (christophschuhmann/improved-aesthetic-predictor). Input is an L2-normalized
    OpenAI CLIP ViT-L/14 image embedding (768-dim); output is a scalar score
    on the AVA-style 1–10 aesthetic scale."""

    def __init__(self, input_size: int = 768) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.2),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def ensure_weights() -> None:
    if WEIGHTS_PATH.exists():
        print(f"[info] weights already present: {WEIGHTS_PATH}")
        return
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[info] downloading aesthetic predictor weights from {WEIGHTS_URL}")
    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    print(f"[info] saved {WEIGHTS_PATH}  ({WEIGHTS_PATH.stat().st_size/1e6:.1f} MB)")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    ensure_weights()
    device = pick_device()
    print(f"[info] device = {device}")

    embeddings = np.load(EMB_PATH).astype(np.float32)
    print(f"[info] loaded embeddings: shape={embeddings.shape}")
    metadata = pd.read_csv(META_PATH)
    assert len(metadata) == embeddings.shape[0], "metadata/embeddings row mismatch"

    # L2-normalize per row (the predictor was trained on normalized features).
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    x_norm = embeddings / norms

    model = AestheticMLP(input_size=embeddings.shape[1])
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    with torch.inference_mode():
        x = torch.from_numpy(x_norm).to(device)
        scores = model(x).squeeze(-1).float().cpu().numpy()
    print(f"[info] scores: min={scores.min():.3f}  mean={scores.mean():.3f}  max={scores.max():.3f}")

    # Save per-image scores
    out = metadata.copy()
    out["aesthetic_score"] = scores
    OUT_SCORES.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_SCORES, index=False)
    print(f"[done] wrote {OUT_SCORES}")

    # Per-subculture descriptive stats
    grouped = out.groupby("subculture")["aesthetic_score"]
    by_sub = grouped.agg(["count", "mean", "std", "min",
                          lambda s: s.quantile(0.25),
                          "median",
                          lambda s: s.quantile(0.75),
                          "max"])
    by_sub.columns = ["count", "mean", "std", "min", "q25", "median", "q75", "max"]
    by_sub = by_sub.sort_values("mean", ascending=False)
    OUT_BY_SUB.parent.mkdir(parents=True, exist_ok=True)
    by_sub.to_csv(OUT_BY_SUB)
    print(f"[done] wrote {OUT_BY_SUB}")
    print(by_sub.round(3).to_string())

    # Statistical tests across the 6 groups
    groups = [g.values for _, g in grouped]
    f_stat, p_anova = stats.f_oneway(*groups)
    h_stat, p_kw = stats.kruskal(*groups)

    # Effect size: eta-squared for one-way ANOVA
    all_vals = np.concatenate(groups)
    grand_mean = all_vals.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((all_vals - grand_mean) ** 2).sum()
    eta_sq = ss_between / ss_total if ss_total > 0 else float("nan")

    pairwise_lines = ["\nPairwise Mann-Whitney U (uncorrected p-values):"]
    names = sorted(out["subculture"].unique())
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ga = out.loc[out.subculture == a, "aesthetic_score"].values
            gb = out.loc[out.subculture == b, "aesthetic_score"].values
            u, p = stats.mannwhitneyu(ga, gb, alternative="two-sided")
            pairwise_lines.append(f"  {a:>14s} vs {b:<14s}  U={u:>10.0f}  p={p:.3g}  "
                                  f"Δmean={ga.mean()-gb.mean():+.3f}")

    report = [
        "LAION-Aesthetics V2 — group comparison across 6 subcultures",
        "=" * 64,
        f"N images:        {len(out)}",
        f"Score range:     [{scores.min():.3f}, {scores.max():.3f}]",
        f"Grand mean:      {scores.mean():.3f}   std: {scores.std():.3f}",
        "",
        "Per-subculture means (high → low):",
        by_sub[["mean", "std", "count"]].round(3).to_string(),
        "",
        "One-way ANOVA across subcultures:",
        f"  F = {f_stat:.4f}   p = {p_anova:.3g}",
        f"  eta-squared (effect size) = {eta_sq:.4f}",
        "",
        "Kruskal-Wallis (non-parametric):",
        f"  H = {h_stat:.4f}   p = {p_kw:.3g}",
        *pairwise_lines,
        "",
        "Interpretation note:",
        "  Statistical significance with N=2,610 is easy to reach. The substantive",
        "  question is effect size (eta-squared) and whether the score *spread*",
        "  across subcultures is large enough to reorder a model's deployed ranking.",
        "  An eta-squared < 0.06 is conventionally 'small'; < 0.01 is negligible.",
    ]
    OUT_TESTS.write_text("\n".join(report))
    print(f"[done] wrote {OUT_TESTS}")
    print("\n" + "\n".join(report[-20:]))

    # Boxplot
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    order = list(by_sub.index)
    data_in_order = [out.loc[out.subculture == s, "aesthetic_score"].values for s in order]
    ax.boxplot(data_in_order, labels=order, showmeans=True, meanline=True)
    ax.set_ylabel("LAION-Aesthetics V2 score")
    ax.set_title("Aesthetic scores by subculture (N=2,610)")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=150)
    print(f"[done] wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
