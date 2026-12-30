"""PIT base checkpoints; same survey/scoring interface as PITSurveyer."""
import gc
import math
import re
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from SurveyLogic.Surveyers.LocalModelSurveyers.LocalVintageSurveyer import LocalVintageSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.NumericProbabilityScorer import (
    DEFAULT_ANSWER_PREFIX, FullForwardBackend, HFCacheBackend, HFTreeBackend,
    NumericProbabilityScorer, select_backend,
)

from SurveyLogic.Surveyers.LocalModelSurveyers.download_pit15b import (
    CUTOFFS, DIMS, model_name, local_revision, generateCutoffs,
)


def parse_percent(raw):
    match = re.fullmatch(r"\s*([+-]?\d+(?:[.,]\d+)?)\s*%?\s*", raw)
    if match is None:
        raise ValueError(f"Expected one signed percentage; PIT generated {raw!r}")
    value = float(match[1].replace(",", "."))
    if not math.isfinite(value):
        raise ValueError(f"Non-finite percentage: {raw!r}")
    return value

class PIT15BSurveyer(LocalVintageSurveyer):
    """Plain completion for PIT-1B (1.5B) or PIT-4B, never PIT-4B-FT."""
    def __init__(self, modelDir, logger, fixedYears: list[int], max_new_tokens=64, temperature=0.7, top_p=0.9,
                 precision="fp16_offload", debug=True, mode="distribution",
                 numeric_min=-10, numeric_max=100, statistic="mean",
                 numeric_mass_threshold=0.0,
                 answer_prefix=DEFAULT_ANSWER_PREFIX, scoring_batch_size=2,
                 scoring_backend="auto", scoring_full_batch_size=1,
                 save_embedding=False, save_numeric_distribution=False,
                 debug_nan=False, debug_rms_norm=False, rms_norm_fp32=False,
                 residual_fp32=False, *, size="1.5b"):
        if size not in DIMS:
            raise ValueError("size must be '1.5b' or '4b' (base)")
        self.size = size
        self.embedding_dim = DIMS[size]
        yearsRange = generateCutoffs(fixedYears) if len(fixedYears) > 0 else generateCutoffs(list(range(2013, 2025)))
        super().__init__(yearsRange.values(), logger)
        self.debug_nan = bool(debug_nan)
        self.debug_rms_norm = bool(debug_rms_norm)
        self.rms_norm_fp32 = bool(rms_norm_fp32)
        self._nan_debug_handles = []
        self.residual_fp32 = bool(residual_fp32)
        self._residual_fp32_handles = []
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
        if self.residual_fp32 and precision != "fp16_offload":
            raise ValueError("residual_fp32 requires precision=fp16_offload")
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
        if CUTOFFS.get(cutoff.year) != cutoff:
            raise ValueError(f"Unknown PIT cutoff: {cutoff}")
        name = model_name(cutoff.year, self.size)
        folder = self.root / name
        try:
            revision = local_revision(folder, self.size)
        except (OSError, ValueError, KeyError) as exc:
            raise RuntimeError(
                f'Invalid {name}: {exc}. Run download_pit15b.py --root "{self.root}" '
                f'--size {self.size} --year {cutoff.year} --refresh'
            ) from exc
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
        width = self.model.get_input_embeddings().weight.shape[-1]
        if width != self.embedding_dim:
            self._unload()
            raise ValueError(f"{name}: expected dimension {self.embedding_dim}, got {width}")
        self.logger.logDebug(f"PIT loaded: {name}, precision={self.precision}, "
                             f"tokenizer={len(self.tokenizer)}, "
                             f"device={self.model.get_input_embeddings().weight.device}")
        if self.residual_fp32:
            self._residual_fp32_handles = self._install_residual_fp32_hooks()
            self.logger.logDebug(
                "PIT residual_fp32: last MLP residual addition and final RMSNorm "
                "in FP32; LM head input cast back to FP16"
            )
        if self.debug_nan:
            self._nan_debug_handles = self._install_nan_debug_hooks()
        return f"Diamegs/{name}", revision

    def _install_residual_fp32_hooks(self):
        """Avoid overflow at the last Block.forward residual addition.

        For the supplied PIT architecture, Block.forward ends with
        x = x + self.mlp(F.rms_norm(...)). Promoting the MLP output before
        that addition keeps the last residual and the final RMSNorm in FP32.
        Cast only the normalized representation back, before lm_head.
        No changes to weights, remote source, Accelerate forward wrappers,
        attention, KV cache or the earlier blocks are needed.
        """
        try:
            last_block = self.model.transformer["h"][-1]
            mlp = last_block.mlp
            head = self.model.get_output_embeddings()
            head_dtype = head.weight.dtype
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "Unsupported PIT architecture for residual_fp32"
            ) from exc
        if head_dtype != torch.float16:
            raise RuntimeError(
                f"residual_fp32 expected FP16 lm_head, got {head_dtype}"
            )

        def promote_mlp_output(module, args, output):
            if not isinstance(output, torch.Tensor) or output.dtype != torch.float16:
                raise RuntimeError("residual_fp32 expected a FP16 MLP output")
            # PyTorch promotes the subsequent residual addition to FP32.
            # Do not cast the unnormalized residual back to FP16.
            return output.float()

        def check_last_block_output(module, args, output):
            if (not isinstance(output, (tuple, list)) or not output
                    or not isinstance(output[0], torch.Tensor)
                    or output[0].dtype != torch.float32):
                raise RuntimeError(
                    "residual_fp32: last block did not return a FP32 residual"
                )

        def cast_normalized_head_input(module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError("residual_fp32 expected a positional lm_head input")
            x = args[0]
            if x.dtype != torch.float32:
                raise RuntimeError(
                    "residual_fp32: final normalized representation is not FP32"
                )
            # In the supplied architecture final RMSNorm is functional and
            # consumes the FP32 residual. Its output is now safe to cast.
            # Register before the scorer's embedding hook so it captures
            # exactly the representation consumed by the original FP16 head.
            return (x.to(dtype=head_dtype), *args[1:])

        handles = []
        try:
            handles.append(mlp.register_forward_hook(promote_mlp_output))
            handles.append(last_block.register_forward_hook(check_last_block_output))
            handles.append(head.register_forward_pre_hook(cast_normalized_head_input))
        except Exception:
            for handle in handles:
                handle.remove()
            raise
        return handles

    @staticmethod
    def _check_finite(x, name):
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            return
        bad = ~torch.isfinite(x)
        if bad.any().item():
            raise ArithmeticError(
                f"Non-finite {name}: shape={tuple(x.shape)}, "
                f"dtype={x.dtype}, device={x.device}, "
                f"NaN={torch.isnan(x).sum().item()}, "
                f"Inf={torch.isinf(x).sum().item()}, "
                f"bad_indices={bad.nonzero()[:8].tolist()}"
            )

    @contextmanager
    def _rms_norm_context(self):
        if not (self.debug_rms_norm or self.rms_norm_fp32):
            yield
            return

        original = F.rms_norm
        calls = 0

        def patched_rms_norm(input, normalized_shape, weight=None, eps=None):
            nonlocal calls
            calls += 1
            x = input
            if self.debug_rms_norm:
                self._check_finite(x, f"BEFORE RMSNorm #{calls}")

            if self.rms_norm_fp32 and x.dtype in (torch.float16, torch.bfloat16):
                effective_eps = eps if eps is not None else torch.finfo(x.dtype).eps
                with torch.autocast(device_type=x.device.type, enabled=False):
                    result = original(
                        x.float(), normalized_shape,
                        weight=weight.float() if weight is not None else None,
                        eps=effective_eps,
                    ).to(x.dtype)
            else:
                result = original(x, normalized_shape, weight=weight, eps=eps)

            if self.debug_rms_norm:
                self._check_finite(result, f"INSIDE RMSNorm #{calls}")
            return result

        F.rms_norm = patched_rms_norm
        try:
            yield
        finally:
            F.rms_norm = original
            if self.debug_rms_norm:
                self.logger.logDebug(f"PIT RMSNorm intercepted calls: {calls}")

    def _install_nan_debug_hooks(self):
        def check_output(value, name):
            if isinstance(value, torch.Tensor):
                self._check_finite(value, name)
            elif isinstance(value, (tuple, list)):
                for i, item in enumerate(value):
                    check_output(item, f"{name}[{i}]")
            elif isinstance(value, dict):
                for key, item in value.items():
                    check_output(item, f"{name}.{key}")

        def make_hook(name):
            def hook(module, args, output):
                check_output(output, name)
            return hook

        def check_head_input(module, args):
            if args:
                self._check_finite(args[0], "BEFORE lm_head")

        handles = []
        for name, module in self.model.named_modules():
            handles.append(module.register_forward_hook(make_hook(name or "model")))
        handles.append(self.model.get_output_embeddings().register_forward_pre_hook(check_head_input))
        return handles

    def _unload(self):
        for handle in self._residual_fp32_handles:
            handle.remove()
        self._residual_fp32_handles = []
        for handle in self._nan_debug_handles:
            handle.remove()
        self._nan_debug_handles = []
        self._scoring_cache_ok = None
        self._scoring_tree_ok = None
        self.numeric_scorer.last_distribution = None
        self.model = self.tokenizer = None
        self.last_distribution = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _context_limit(self):
        cfg = self.model.config
        return min([2048] + [int(getattr(cfg, k)) for k in
                              ("max_position_embeddings", "block_size", "n_positions")
                              if getattr(cfg, k, None)])

    @torch.inference_mode()
    def _generate(self, instruction):
        with self._rms_norm_context():
            text = instruction.strip()
            encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
            device = self.model.get_input_embeddings().weight.device
            inputs = encoded["input_ids"].to(device)
            limit = self._context_limit()
            if inputs.shape[1] + self.max_new_tokens > limit:
                raise ValueError(f"{inputs.shape[1]} prompt + {self.max_new_tokens} reserved > {limit}")
            generated = []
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
                if "\n" in self.tokenizer.decode([token]) and self.tokenizer.decode(generated).strip():
                    stop_reason = "newline"
                    break
                inputs = torch.cat((inputs, inputs.new_tensor([[token]])), dim=1)
            raw = self.tokenizer.decode(generated, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            if self.debug:
                self.logger.logDebug(f"PIT raw ({stop_reason}): {raw!r}; ids={generated}")
            return raw.strip().partition("\n")[0].strip()

    @torch.inference_mode()
    def _numeric_distribution(self, text):
        with self._rms_norm_context():
            self.last_distribution = None
            self.numeric_scorer.last_distribution = None
            device = self.model.get_input_embeddings().weight.device
            limit = self._context_limit()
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
                    f'PIT-base-{self.size}', add_special_tokens=False,
                    embedding_model=self.model if self.save_embedding else None)
            finally:
                self.last_distribution = self.numeric_scorer.last_distribution

    def _answer(self, system_prompt, prompt):
        text = "\n\n".join(part.strip() for part in
                            (system_prompt, prompt, self.answer_prefix) if part.strip())
        if self.mode != "free":
            result = self._numeric_distribution(text)
            if self.save_embedding and len(result.get("embedding", ())) != self.embedding_dim:
                raise RuntimeError(f"Expected a {self.embedding_dim}-element PIT embedding")
            return str(round(result[self.statistic], 4))
        raw = self._generate(text)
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
