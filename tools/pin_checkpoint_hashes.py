"""
Resolve the HuggingFace commit SHA for each scorer's checkpoint and write it
back into the sidecar metas at data/scores/scores_<scorer>.meta.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi


REPO_ROOT = Path(__file__).resolve().parents[1]
SCORES_DIR = REPO_ROOT / "data" / "scores"

# Each scorer's HF repo. LAION-A V2 is a raw .pth on a GitHub repo (not HF), so
# we record the GitHub commit by URL convention rather than HF SHA.
SCORERS = [
    {"meta": "scores_laion_v2.meta.json",
     "kind": "github",
     "repo": "christophschuhmann/improved-aesthetic-predictor",
     "ref":  "main",
     "file": "sac+logos+ava1-l14-linearMSE.pth"},
    {"meta": "scores_pickscore.meta.json",
     "kind": "hf",
     "repo": "yuvalkirstain/PickScore_v1"},
    {"meta": "scores_image_reward.meta.json",
     "kind": "hf",
     "repo": "THUDM/ImageReward"},
    {"meta": "scores_hps_v2.meta.json",
     "kind": "hf",
     "repo": "xswu/HPSv2"},
]


def resolve_commit(api: HfApi, entry: dict) -> str:
    if entry["kind"] == "hf":
        info = api.model_info(entry["repo"])
        return info.sha
    if entry["kind"] == "github":
        # Best-effort: record the canonical raw URL plus ref. A true GitHub
        # commit SHA would require gh API; the URL+ref pin is enough to locate
        # the file deterministically.
        return f"github:{entry['repo']}@{entry['ref']}/{entry['file']}"
    raise ValueError(entry["kind"])


def main() -> None:
    api = HfApi()
    for entry in SCORERS:
        meta_path = SCORES_DIR / entry["meta"]
        if not meta_path.exists():
            print(f"[skip] {meta_path.name} (no sidecar — was the full run done?)")
            continue
        meta = json.loads(meta_path.read_text())
        old = meta.get("checkpoint_commit")
        try:
            new = resolve_commit(api, entry)
        except Exception as exc:
            print(f"[FAIL] {entry['repo']}: {exc}")
            continue
        meta["checkpoint_commit"] = new
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[ok]  {entry['repo']:>40s}  {old!s:>20s}  ->  {new}")


if __name__ == "__main__":
    main()
