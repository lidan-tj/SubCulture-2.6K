# SubCulture-2.6K

Code for auditing aesthetic predictors across six text-to-image subcultural visual languages: Cottagecore, Cyberpunk, Dark Academia, Goblincore, Synthwave, and Y2K.

The dataset is hosted separately on Hugging Face: <https://huggingface.co/datasets/kiwili/subculture-2.6k>. This repo keeps the analysis code, Croissant metadata, environment pins, and prompt/content-scan utilities.

## Contents

```text
analysis/       scoring, feature extraction, color/CLIP analysis, regressions
tools/          NSFW scan and checkpoint hash helper
tools/wordlists/ LDNOOBW English wordlist used by the prompt scan
environments/   scorer-specific pip requirement files
croissant.json  ML Croissant 1.0 dataset description
requirements.txt general analysis requirements
```

`data/`, `logs/`, and local `.envs/` are ignored. Download `data/` before running scripts:

```bash
pip install huggingface_hub
huggingface-cli download kiwili/subculture-2.6k --repo-type dataset --local-dir data
```

Expected `data/` inputs include `images/`, `clip_metadata.csv`, `clip_embeddings.npy`, `color_analysis/`, `prompts/`, `scores/`, and `interpretable_features.csv`.

## Setup

Use Python 3.10.

```bash
pip install -r requirements.txt

# Only needed when re-running specific deployed scorers:
pip install -r environments/subc-pick.requirements.txt
pip install -r environments/subc-hps.requirements.txt
pip install -r environments/subc-ir.requirements.txt
```

LAION-Aesthetics uses `data/models/sac+logos+ava1-l14-linearMSE.pth`; `analysis/compute_aesthetics_scores.py` can download it from the public `christophschuhmann/improved-aesthetic-predictor` source.

## Main Commands

```bash
# CLIP embeddings
python analysis/extract_clip_embeddings.py
python analysis/verify_clip_embeddings.py

# Color and CLIP subculture analyses
python analysis/cross_subculture_color_analysis.py
python analysis/clip_subculture_analysis.py

# Aesthetic scorer outputs
python analysis/score_images.py --scorer laion
python analysis/score_images.py --scorer pick
python analysis/score_images.py --scorer ir
python analysis/score_images.py --scorer hps

# Cross-scorer and interpretable-feature analyses
python analysis/cross_scorer_analysis.py
python analysis/extract_interpretable_features.py
python analysis/regression.py
```

Prompt utilities:

```bash
python tools/scan_prompts_nsfw.py
python tools/pin_checkpoint_hashes.py
```

## Outputs

Analysis scripts write regenerated summaries, reports, and figures to `analysis/results/`. Scorer reruns write `data/scores/scores_{laion_v2,pickscore,image_reward,hps_v2}.csv` plus `.meta.json` sidecars.

## Citation

```bibtex
@inproceedings{subculture2626,
  title = {Beyond a Single Score: An Audit of Aesthetic Evaluation in Text-to-Image Pipelines Across Subcultural Visual Languages},
  author = {[ANON for review]},
  booktitle = {NeurIPS 2026 Evaluations and Datasets Track},
  year = {2026}
}
```

## License

Dataset: CC-BY-NC-SA 4.0.
