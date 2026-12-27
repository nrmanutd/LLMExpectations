import gc
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from SurveyLogic.Surveyers.LocalModelSurveyers.LocalVintageSurveyer import LocalVintageSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.NumericProbabilityScorer import (
    DEFAULT_ANSWER_PREFIX, FullForwardBackend, HFCacheBackend, HFTreeBackend,
    NumericProbabilityScorer, select_backend,
)


class DatedGPTSurveyer(LocalVintageSurveyer):
    def __init__(self, modelDir, logger, fixedYears: list[int], max_new_tokens=12, temperature=0.7, top_p=1.0,
                 debug=True, mode="distribution",
                 numeric_min=-10, numeric_max=100, statistic="mean",
                 numeric_mass_threshold=0.0,
                 answer_prefix=DEFAULT_ANSWER_PREFIX,
                 scoring_batch_size=8, scoring_backend="auto", scoring_full_batch_size=1,
                 save_embedding=False, save_numeric_distribution=False):
        yearsRange = fixedYears if len(fixedYears) > 0 else range(2013, 2025)
        super().__init__((date(y, 12, 31) for y in yearsRange), logger)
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
        self.temperature = temperature
        self.top_p = top_p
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
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the PyTorch installation and GPU driver.")
        folder = self.root / str(cutoff.year)
        receipt = folder / "revision.txt"
        if not receipt.is_file():
            raise FileNotFoundError(f"Download vintage {cutoff.year} first: {folder}")

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.float16, attn_implementation="eager",
        ).to("cuda").eval()
        return f"datedgpt/datedgpt-{cutoff.year}-instruct", receipt.read_text().strip()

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
    def _numeric_distribution(self, text):
        self.last_distribution = None
        self.numeric_scorer.last_distribution = None
        device = self.model.get_input_embeddings().weight.device
        limit = self.model.config.max_position_embeddings
        def full():
            return FullForwardBackend(
                lambda ids: self.model(input_ids=ids, use_cache=False).logits,
                device, self.scoring_full_batch_size)
        def fast():
            return HFCacheBackend(self.model, device, self.scoring_batch_size)
        def tree():
            return HFTreeBackend(self.model, device, self.scoring_batch_size)
        backend = select_backend(self, text, fast, full, limit,
                                 add_special_tokens=False, tree_factory=tree)
        try:
            return self.numeric_scorer.score(
                self.tokenizer, text, backend, limit, self.logger,
                'DatedGPT', add_special_tokens=False,
                embedding_model=self.model if self.save_embedding else None)
        finally:
            self.last_distribution = self.numeric_scorer.last_distribution

    def _format_prompt(self, system_prompt, prompt):
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": prompt.strip()},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        # Preserve the native assistant header and its whitespace.
        return rendered + self.answer_prefix

    @torch.inference_mode()
    def _answer(self, system_prompt, prompt):
        self.last_distribution = None
        text = self._format_prompt(system_prompt, prompt)
        if self.mode != "free":
            result = self._numeric_distribution(text)
            return str(round(result[self.statistic], 4))

        inputs = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False,
            truncation=False).to(self.model.get_input_embeddings().weight.device)
        n = inputs.input_ids.shape[1]
        limit = self.model.config.max_position_embeddings
        if n + self.max_new_tokens > limit:
            raise ValueError(f"{n} prompt + {self.max_new_tokens} reserved > {limit}")
        kwargs = dict(max_new_tokens=self.max_new_tokens,
                      do_sample=self.temperature > 0,
                      eos_token_id=self.tokenizer.eos_token_id,
                      pad_token_id=self.tokenizer.eos_token_id)
        if self.temperature > 0:
            kwargs.update(temperature=self.temperature, top_p=self.top_p, top_k=0)
        output = self.model.generate(**inputs, **kwargs)
        return self.tokenizer.decode(output[0, n:], skip_special_tokens=True)
