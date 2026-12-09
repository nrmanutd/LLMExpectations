import calendar
import gc
import math
import re
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from SurveyLogic.Surveyers.LocalModelSurveyers.LocalVintageSurveyer import LocalVintageSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.NumericProbabilityScorer import (
    DEFAULT_ANSWER_PREFIX, FullForwardBackend, HFCacheBackend, HFTreeBackend,
    NumericProbabilityScorer, select_backend,
)

CUTOFFS = {}
for year in [2013, 2015, 2018, 2020, 2023, 2024]:
    month = 11 if year == 2015 else 12
    CUTOFFS[year] = date(year, month, calendar.monthrange(year, month)[1])

def parse_percent(raw):
    match = re.fullmatch(r"\s*([+-]?\d+(?:[.,]\d+)?)\s*%?\s*", raw)
    if match is None:
        raise ValueError(f"Expected one signed percentage; PIT generated {raw!r}")
    value = float(match[1].replace(",", "."))
    if not math.isfinite(value):
        raise ValueError(f"Non-finite percentage: {raw!r}")
    return value

def model_name(year):
    return f"PIT-4B-FT-{CUTOFFS[year]:%Y%m}"

class PITSurveyer(LocalVintageSurveyer):
    def __init__(self, modelDir, logger, max_new_tokens=64, temperature=0.7, top_p=0.9,
                 precision="fp16_offload", debug=True, mode="distribution",
                 numeric_min=-10, numeric_max=100, statistic="mean",
                 numeric_mass_threshold=0.0,
                 answer_prefix=DEFAULT_ANSWER_PREFIX, scoring_batch_size=2,
                 scoring_backend="auto", scoring_full_batch_size=1,
                 save_embedding=False, save_numeric_distribution=False):
        super().__init__(CUTOFFS.values(), logger)
        self.save_embedding = bool(save_embedding)
        self.save_numeric_distribution = bool(save_numeric_distribution)
        if mode == "free" and (self.save_embedding or self.save_numeric_distribution):
            raise ValueError("Saving embeddings/distributions requires distribution mode")
        if not 1 <= max_new_tokens < 2048:
            raise ValueError("max_new_tokens must be 1..2047")
        self.root = Path(modelDir)
        self.max_new_tokens = max_new_tokens
        self.model = self.tokenizer = None
        if temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid temperature or top_p")
        if precision not in {"nf4", "int8", "fp32_cpu", "fp16_offload"}:
            raise ValueError("Unknown precision")
        self.temperature = temperature
        self.top_p = top_p
        self.precision = precision
        self.debug = debug
        if mode not in {"distribution", "distribution_multi_token", "free"}:
            raise ValueError("mode must be distribution, distribution_multi_token or free")
        if not isinstance(scoring_batch_size, int) or scoring_batch_size < 1:
            raise ValueError("scoring_batch_size must be a positive integer")
        if scoring_backend not in {"auto", "trie", "cache", "full"}:
            raise ValueError("scoring_backend must be auto, trie, cache or full")
        self.mode = mode
        self.scoring_batch_size = scoring_batch_size
        if not isinstance(scoring_full_batch_size, int) or scoring_full_batch_size < 1:
            raise ValueError("scoring_full_batch_size must be a positive integer")
        self.scoring_full_batch_size = scoring_full_batch_size
        self.scoring_backend = scoring_backend
        self.numeric_min = numeric_min
        self.numeric_max = numeric_max
        self.statistic = statistic
        self.numeric_mass_threshold = numeric_mass_threshold
        self.answer_prefix = answer_prefix
        self.last_distribution = None
        self.numeric_scorer = NumericProbabilityScorer(
            numeric_min, numeric_max, statistic, numeric_mass_threshold, debug)
        self._scoring_cache_ok = None
        self._scoring_tree_ok = None

    def _load(self, cutoff):
        self._scoring_cache_ok = None
        self._scoring_tree_ok = None
        self.last_distribution = None
        self.numeric_scorer.last_distribution = None
        name = model_name(cutoff.year)
        folder = self.root / name
        ready = folder / "revision.txt"
        if not ready.is_file():
            raise FileNotFoundError(f"Run download_pit.py --root \"{self.root}\" --year {cutoff.year}")
        if self.precision != "fp32_cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in this Python interpreter")
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=True)
        kwargs = dict(local_files_only=True, trust_remote_code=True,
                      use_safetensors=True)
        if self.precision == "fp32_cpu":
            kwargs.update(dtype=torch.float32, device_map={"": "cpu"})
        elif self.precision == "fp16_offload":
            kwargs.update(dtype=torch.float16, device_map="auto",
                          max_memory={0: "6GiB", "cpu": "16GiB"})
        else:
            quant = (BitsAndBytesConfig(load_in_8bit=True)
                     if self.precision == "int8" else
                     BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16))
            kwargs.update(quantization_config=quant, dtype=torch.float16,
                          device_map={"": 0})
        self.model = AutoModelForCausalLM.from_pretrained(folder, **kwargs).eval()
        self.logger.logDebug(f"PIT loaded: {name}, precision={self.precision}, "
                             f"tokenizer={len(self.tokenizer)}, "
                             f"device={self.model.get_input_embeddings().weight.device}")
        return f"Diamegs/{name}", ready.read_text(encoding="ascii").strip()

    def _unload(self):
        self._scoring_cache_ok = None
        self._scoring_tree_ok = None
        self.numeric_scorer.last_distribution = None
        self.model = self.tokenizer = None
        self.last_distribution = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _generate(self, instruction):
        # Author chat format: no assistant prefill.
        text = f"<|user|>\n{instruction.strip()}\n<|assistant|>\n"
        encoded = self.tokenizer(text, return_tensors="pt")
        device = self.model.get_input_embeddings().weight.device
        inputs = encoded["input_ids"].to(device)
        limit = min(2048, getattr(self.model.config, "max_position_embeddings", 2048) or 2048)
        if inputs.shape[1] + self.max_new_tokens > limit:
            raise ValueError(f"{inputs.shape[1]} prompt + {self.max_new_tokens} reserved > {limit}")
        generated = []
        end_ids = self.tokenizer.encode("<|end|>", add_special_tokens=False)
        stop_reason = "token_limit"
        for step in range(self.max_new_tokens):
            # Full forward, avoiding custom-architecture KV-cache issues.
            logits = self.model(input_ids=inputs, use_cache=False).logits[0, -1, :len(self.tokenizer)].float()
            if not torch.isfinite(logits).all().item():
                raise ArithmeticError(f"Non-finite PIT logits ({self.precision}) at step {step}")
            if step == 0 and self.debug:
                probs = torch.softmax(logits, dim=-1)
                vals, inds = probs.topk(10)
                self.logger.logDebug("PIT first-token probabilities: " + repr([
                    (self.tokenizer.decode([i]), round(p, 6))
                    for i, p in zip(inds.tolist(), vals.tolist())]))
            if self.temperature == 0:
                token = logits.argmax().item()
            else:
                sorted_logits, indices = torch.sort(logits / self.temperature, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                remove = probs.cumsum(0) - probs >= self.top_p
                probs = probs.masked_fill(remove, 0)
                token = indices[torch.multinomial(probs, 1)].item()
            if token == self.tokenizer.eos_token_id:
                stop_reason = "eos"
                break
            generated.append(token)
            if end_ids and generated[-len(end_ids):] == end_ids:
                stop_reason = "end_marker"
                break
            inputs = torch.cat((inputs, inputs.new_tensor([[token]])), dim=1)
        raw = self.tokenizer.decode(generated, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        if self.debug:
            self.logger.logDebug(f"PIT raw ({stop_reason}): {raw!r}; ids={generated}")
        return raw.partition("<|end|>")[0].strip()

    @torch.inference_mode()
    def _numeric_distribution(self, text):
        self.last_distribution = None
        self.numeric_scorer.last_distribution = None
        device = self.model.get_input_embeddings().weight.device
        limit = min(2048, getattr(self.model.config, "max_position_embeddings", 2048) or 2048)
        def full():
            return FullForwardBackend(
                lambda ids: self.model(input_ids=ids, use_cache=False).logits,
                device, self.scoring_full_batch_size)
        def fast():
            return HFCacheBackend(self.model, device, self.scoring_batch_size)
        def tree():
            return HFTreeBackend(self.model, device, self.scoring_batch_size)
        backend = select_backend(self, text, fast, full, limit,
                                 add_special_tokens=True, tree_factory=tree)
        try:
            return self.numeric_scorer.score(
                self.tokenizer, text, backend, limit, self.logger,
                'PIT', add_special_tokens=True,
                embedding_model=self.model if self.save_embedding else None)
        finally:
            self.last_distribution = self.numeric_scorer.last_distribution

    def _answer(self, system_prompt, prompt):
        if self.mode != "free":
            text = (f"<|user|>\n{system_prompt.strip()}\n\n{prompt.strip()}\n"
                    f"<|assistant|>\n{self.answer_prefix}")
            result = self._numeric_distribution(text)
            return str(round(result[self.statistic], 4))
        raw = self._generate(f"{system_prompt.strip()}\n\n{prompt.strip()}")
        # Preserve strict survey format; never extract an arbitrary number from prose.
        parse_percent(raw)
        return raw

    def test_generation(self):
        """Call after loading a vintage; bypass survey-specific validation."""
        if self.model is None:
            raise RuntimeError("Load a vintage first")
        for question in (
            "What is two plus two?",
            "What is the capital of France?",
            "Prices have been stable. What inflation rate do you expect next year? Reply with one percentage.",
            "Prices have been rising rapidly. What inflation rate do you expect next year? Reply with one percentage.",
        ):
            self.logger.logDebug(f"PIT test: {question} => {self._generate(question)!r}")
