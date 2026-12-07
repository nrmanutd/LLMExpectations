"""PyCharm: run without arguments to download the December 2013 checkpoint."""
import argparse
import calendar
from datetime import date
from pathlib import Path

DEFAULT_ROOT = Path(r"..\..\..\LLMModels\pit")
CUTOFFS = {}
for year in range(2013, 2025):
    month = 11 if year == 2015 else 12
    CUTOFFS[year] = date(year, month, calendar.monthrange(year, month)[1])


def model_name(year):
    return f"PIT-4B-FT-{CUTOFFS[year]:%Y%m}"


def download(root, year):
    from filelock import FileLock
    from huggingface_hub import HfApi, snapshot_download

    name = model_name(year)
    repo = f"Diamegs/{name}"
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".download.lock")):
        pin = folder / "download-revision.txt"
        if not pin.exists():
            sha = HfApi().model_info(repo).sha
            temp = folder / "download-revision.tmp"
            temp.write_text(sha, encoding="ascii")
            temp.replace(pin)
        sha = pin.read_text(encoding="ascii").strip()
        print(f"{repo} @ {sha} -> {folder}", flush=True)
        snapshot_download(repo_id=repo, revision=sha, local_dir=folder,
                          allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja"])
        for filename in ("model.safetensors", "config.json", "tokenizer.json",
                         "modeling_pit.py", "configuration_pit.py"):
            if not (folder / filename).is_file():
                raise FileNotFoundError(folder / filename)
        temp = folder / "revision.tmp"
        temp.write_text(sha, encoding="ascii")
        temp.replace(folder / "revision.txt")
        print("Ready:", folder, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--year", type=int, choices=CUTOFFS, default=2013)
    args = parser.parse_args()

    years = [2014, 2016, 2017, 2019, 2021, 2022]
    for year in years:
        download(args.root, year)
