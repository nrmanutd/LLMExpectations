"""Download one or more immutable model snapshots. Run before survey inference."""
import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--years", nargs="+", type=int, choices=range(2013, 2025),
                        default=list(range(2013, 2025)))
    args = parser.parse_args()
    for year in args.years:
        repo = f"datedgpt/datedgpt-{year}-instruct"
        folder = args.root / str(year)
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / "revision.txt"
        revision = receipt.read_text().strip() if receipt.exists() else HfApi().model_info(repo).sha
        snapshot_download(repo, revision=revision, local_dir=folder,
                          allow_patterns=["*.json", "*.jinja", "*.model", "*.safetensors"])
        if not any(folder.glob("*.safetensors")):
            raise FileNotFoundError(f"No safetensors weights downloaded for {repo}")
        receipt.write_text(revision)
        print(f"{repo} @ {revision} -> {folder.resolve()}")


if __name__ == "__main__":
    main()
