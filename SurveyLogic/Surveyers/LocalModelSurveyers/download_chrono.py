"""Run in PyCharm with no arguments for 2013, or pass --years 2013-2024."""
import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def years_arg(value):
    years = set()
    try:
        for part in value.split(","):
            ends = [int(y) for y in part.split("-")]
            if len(ends) not in (1, 2) or not 1999 <= ends[0] <= ends[-1] <= 2024:
                raise ValueError
            years.update(range(ends[0], ends[-1] + 1))
    except ValueError:
        raise argparse.ArgumentTypeError("Use e.g. 2013, 2013-2024 or 1999-2024")
    return sorted(years)


def fetch(repo, folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    pin = folder / "download-revision.txt"
    if pin.exists():
        revision = pin.read_text().strip()
    else:
        revision = HfApi().model_info(repo).sha
        temporary = folder / "download-revision.tmp"
        temporary.write_text(revision)
        temporary.replace(pin)
    print(f"{repo} @ {revision} -> {folder}", flush=True)
    snapshot_download(repo_id=repo, revision=revision, local_dir=folder,
                      allow_patterns=files)
    for name in files:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    receipt = folder / "revision.tmp"
    receipt.write_text(revision)
    receipt.replace(folder / "revision.txt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(r"..\..\..\LLMModels\chrono"))
    parser.add_argument("--years", type=years_arg, default=list(range(2013, 2024)))
    args = parser.parse_args()
    fetch("openai-community/gpt2", args.root / "tokenizer",
          ["vocab.json", "merges.txt"])
    for year in args.years:
        fetch(f"manelalab/chrono-gpt-instruct-v1-{year}1231", args.root / str(year),
              ["ChronoGPT_instruct.py", "config.json", "pytorch_model.bin"])


if __name__ == "__main__":
    main()
