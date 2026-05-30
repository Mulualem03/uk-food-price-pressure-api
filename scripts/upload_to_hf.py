"""Upload model artifacts to Hugging Face Hub.

Usage:
  pip install huggingface_hub
  huggingface-cli login
  python scripts/upload_to_hf.py --repo-id your-username/uk-food-price-pressure-api
"""
from __future__ import annotations

import argparse
from huggingface_hub import HfApi, create_repo

from src.config import MODELS_DIR


def main(repo_id: str):
    create_repo(repo_id, repo_type="model", exist_ok=True)
    api = HfApi()
    for filename in ["food_price_pressure_model.joblib", "model_metadata.json", "latest_features.csv"]:
        api.upload_file(
            path_or_fileobj=str(MODELS_DIR / filename),
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="model",
        )
    print(f"Uploaded model artifacts to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    main(args.repo_id)
