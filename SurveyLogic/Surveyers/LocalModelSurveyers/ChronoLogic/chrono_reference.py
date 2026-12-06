"""Local loader for the original ManelaLab extract_response function."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers


class LocalGPT2:
    """Expose the encode/decode interface used by the released inference script."""
    def __init__(self, folder):
        self.backend = Tokenizer(models.BPE.from_file(str(folder / "vocab.json"),
                                                      str(folder / "merges.txt")))
        self.backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.backend.decoder = decoders.ByteLevel()
        self.end = "<|endoftext|>"
        self.backend.add_special_tokens([self.end])
        if self.backend.token_to_id(self.end) != 50256 or self.encode("Hello") != [15496]:
            raise ValueError(f"Expected GPT-2 tokenizer in {folder}")

    def encode(self, text, allowed_special=()):
        if self.end in text and self.end not in allowed_special:
            raise ValueError("Unexpected GPT-2 end marker in input")
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=False)


def load_year_weights(repo_id, root, device="auto"):
    match = re.fullmatch(r"manelalab/chrono-gpt-instruct-v1-(\d{4})1231", repo_id)
    if not match:
        raise ValueError(f"Invalid annual ChronoGPT-Instruct repository: {repo_id}")
    root = Path(root)
    folder = root / match[1]
    if not (folder / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Download vintage {match[1]} into {folder} first")

    # Keep the author's BF16 forward intact. Turing lacks native BF16 Tensor Cores.
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else "cpu"
    device = torch.device(device)
    tokenizer = LocalGPT2(root / "tokenizer")
    path = folder / "ChronoGPT_instruct.py"
    spec = importlib.util.spec_from_file_location(f"chrono_author_{match[1]}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = json.loads((folder / "config.json").read_text())
    with torch.device("meta"):
        model = module.ChronoGPT(**config)
    weights = torch.load(folder / "pytorch_model.bin", weights_only=True,
                         mmap=True, map_location="cpu")
    model.load_state_dict(weights, strict=True, assign=True)
    # cos/sin are nonpersistent; only positions in the 1792-token window are used.
    for block in model.blocks:
        rotary = block.attn.rotary
        rotary.max_seq_len = 1792
        rotary._create_buffers(device="cpu")
    model = model.to(device).eval()
    return model, tokenizer, device, module.extract_response
