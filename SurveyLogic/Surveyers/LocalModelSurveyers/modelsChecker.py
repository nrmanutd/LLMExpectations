from pathlib import Path
from huggingface_hub import HfApi
import hashlib

repo_id = "Diamegs/PIT-4B-FT-202412"

folder = Path(
    r"E:\Work\LLMExpectations\LLMModels\pit\PIT-4B-FT-202412"
)

api = HfApi()

info = api.model_info(
    repo_id,
    files_metadata=True
)

for file in info.siblings:
    path = folder / file.rfilename

    if not path.exists():
        print(f"MISSING: {file.rfilename}")
        continue

    if file.size != path.stat().st_size:
        print(f"SIZE MISMATCH: {file.rfilename}")
        continue

    if file.lfs and file.lfs.sha256:
        print(f"Checking SHA256: {file.rfilename}", flush=True)

        with path.open("rb") as f:
            actual_hash = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        if actual_hash == file.lfs.sha256:
            print(f"SHA256 OK: {file.rfilename}")
        else:
            print(f"SHA256 MISMATCH: {file.rfilename}")
    else:
        print(f"SIZE OK: {file.rfilename}")