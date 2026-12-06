import gc
import math
import re
import calendar
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from SurveyLogic.Surveyers.LocalModelSurveyers.LocalVintageSurveyer import LocalVintageSurveyer

CUTOFFS = {}
for year in range(2013, 2025, 5):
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
                 answer_prefix="My estimate of annual inflation in percent is"):
        super().__init__(CUTOFFS.values(), logger)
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
        if mode not in {"distribution", "free"}:
            raise ValueError("mode must be distribution or free")
        if statistic not in {"mean", "median", "mode"}:
            raise ValueError("statistic must be mean, median or mode")
        if not isinstance(numeric_min, int) or not isinstance(numeric_max, int) or numeric_min > numeric_max:
            raise ValueError("Invalid integer candidate range")
        if not 0 <= numeric_mass_threshold <= 1:
            raise ValueError("numeric_mass_threshold must be in [0, 1]")
        self.mode = mode
        self.numeric_min = numeric_min
        self.numeric_max = numeric_max
        self.statistic = statistic
        self.numeric_mass_threshold = numeric_mass_threshold
        self.answer_prefix = answer_prefix
        self.last_distribution = None
        self._numeric_token_cache = None

    def _load(self, cutoff):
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
        self.model = self.tokenizer = None
        self._numeric_token_cache = None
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

    def _numeric_tokens(self):
        """Map single-token integer spellings to values (including whitespace variants).

        Scan once per vintage so alternate token spellings are not lost.
        A token is counted only once. Multi-token numbers are not scored.
        """
        if self._numeric_token_cache is not None:
            return self._numeric_token_cache
        special = set(self.tokenizer.all_special_ids)
        candidates = {}
        for token_id in sorted(set(self.tokenizer.get_vocab().values())):
            if token_id in special:
                continue
            piece = self.tokenizer.decode([token_id], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
            # Accept only an entire signed integer, optionally with a percent sign.
            match = re.fullmatch(r"[ \t]*([+-]?[0-9]+)[ \t]*%?[ \t]*", piece)
            if match is None:
                continue
            value = int(match[1])
            if self.numeric_min <= value <= self.numeric_max:
                candidates[token_id] = value
        self._numeric_token_cache = candidates
        return candidates

    @torch.inference_mode()
    def _numeric_distribution(self, text):
        encoded = self.tokenizer(text, return_tensors="pt")
        device = self.model.get_input_embeddings().weight.device
        inputs = encoded["input_ids"].to(device)
        limit = min(2048, getattr(self.model.config, "max_position_embeddings", 2048) or 2048)
        if inputs.shape[1] + 1 > limit:
            raise ValueError(f"{inputs.shape[1]} prompt + 1 reserved > {limit}")
        self.last_distribution = None
        # Exactly one forward pass. Normalize over the real tokenizer vocabulary,
        # not padded output rows. Do not apply temperature/top-p to these logits.
        logits = self.model(input_ids=inputs, use_cache=False).logits[0, -1].float()
        vocab_ids = sorted(set(self.tokenizer.get_vocab().values()))
        if not vocab_ids or vocab_ids[-1] >= logits.numel():
            raise ValueError("PIT tokenizer and model vocabulary sizes are incompatible")
        valid_ids = torch.tensor(vocab_ids, device=logits.device, dtype=torch.long)
        valid_logits = logits.index_select(0, valid_ids)
        if not torch.isfinite(valid_logits).all().item():
            raise ArithmeticError(f"Non-finite PIT logits ({self.precision})")
        log_z = torch.logsumexp(valid_logits, dim=0)

        # Verify the actual decoded continuation in context: standalone decoding
        # can hide leading spaces or other tokenizer-specific behavior.
        context_ids = inputs[0].tolist()
        decoded_context = self.tokenizer.decode(context_ids, skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
        candidates = {}
        for token_id, value in self._numeric_tokens().items():
            decoded = self.tokenizer.decode(context_ids + [token_id], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
            if not decoded.startswith(decoded_context):
                continue
            suffix = decoded[len(decoded_context):]
            match = re.fullmatch(r"[ \t]*([+-]?[0-9]+)[ \t]*%?[ \t]*", suffix)
            if match is not None and int(match[1]) == value:
                candidates[token_id] = value
        if not candidates:
            raise ValueError("No valid single-token numerical candidates")
        token_ids = list(candidates)
        candidate_logits = logits.index_select(0, torch.tensor(token_ids, device=logits.device))
        log_mass = (torch.logsumexp(candidate_logits, dim=0) - log_z).item()
        mass = math.exp(log_mass)
        weights = torch.softmax(candidate_logits, dim=0).tolist()
        distribution = {}
        for token_id, weight in zip(token_ids, weights):
            value = candidates[token_id]
            distribution[value] = distribution.get(value, 0.0) + weight
        distribution = dict(sorted(distribution.items()))
        mean = sum(x * p for x, p in distribution.items())
        cumulative = 0.0
        median = next(reversed(distribution))
        for x, p in distribution.items():
            cumulative += p
            if cumulative >= 0.5:
                median = x
                break
        mode = max(distribution, key=distribution.get)
        std = math.sqrt(sum(p * (x - mean) ** 2 for x, p in distribution.items()))
        result = dict(mean=mean, median=median, mode=mode, std=std,
                      numeric_mass=mass, log_numeric_mass=log_mass,
                      distribution=distribution, prompt_tokens=inputs.shape[1],
                      missing_values=[x for x in range(self.numeric_min, self.numeric_max + 1)
                                      if x not in distribution])
        self.last_distribution = result
        self.logger.logDebug(
            f"PIT numeric: mean={mean:.4f}, median={median}, mode={mode}, "
            f"std={std:.4f}, mass={mass:.6g}, log_mass={log_mass:.4f}, "
            f"coverage={len(distribution)}/{self.numeric_max-self.numeric_min+1}, "
            f"prompt_tokens={inputs.shape[1]}")
        if self.debug:
            self.logger.logDebug(f"PIT missing candidates: {result['missing_values']}")
            self.logger.logDebug("PIT top numerical answers: " + repr(
                sorted(distribution.items(), key=lambda item: item[1], reverse=True)[:10]))
            self.logger.logDebug("PIT numerical distribution: " + repr(distribution))
        if self.numeric_mass_threshold > 0 and log_mass < math.log(self.numeric_mass_threshold):
            raise ValueError(f"PIT numerical mass {mass:.6g} below threshold {self.numeric_mass_threshold}")
        return result

    def _answer(self, system_prompt, prompt):
        if self.mode == "distribution":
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
