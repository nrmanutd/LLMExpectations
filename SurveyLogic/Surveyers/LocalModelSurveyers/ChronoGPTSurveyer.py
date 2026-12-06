from contextlib import contextmanager, ExitStack
from time import perf_counter
import gc
import json
import math
import re
import sys
import types
from datetime import date
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from SurveyLogic.Surveyers.LocalModelSurveyers.LocalVintageSurveyer import LocalVintageSurveyer

SURVEY_PERCENT = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s+)?"                 # необязательный маркер списка
    r"(?:consumer price changes?\s*:\s*)?"     # подпись из вашего лога
    r"(?P<value>[+\-−]?(?:\d+(?:[.,]\d+)?|[.,]\d+))\s*%",
    re.IGNORECASE,
)


def load_architecture(path):
    # Cast embedding outputs before the first RMSNorm and before value mixing.
    # The author's CastedLinear converts each weight to the activation dtype.
    source = path.read_text(encoding="utf-8")
    for expression in ("emb(inputs).bfloat16()", "self.embed(inputs).bfloat16()"):
        if source.count(expression) != 1:
            raise RuntimeError(f"Unexpected Chrono architecture in {path}: {expression}")
        source = source.replace(expression, expression.replace(".bfloat16()", ".float()"))
    module = types.ModuleType(f"local_chrono_instruct_{path.parent.name}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.ChronoGPT


def rotate_at(rotary, x, offset):
    end = offset + x.size(1)
    cos = rotary.cos[None, offset:end, None, :]
    sin = rotary.sin[None, offset:end, None, :]
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos + b * sin, b * cos - a * sin), dim=-1).type_as(x)


def cached_attention(layer, capacity):
    keys = values = None
    used = 0

    def forward(x, ve):
        nonlocal keys, values, used
        batch, length, width = x.shape
        end = used + length
        if end > capacity or (used and length != 1):
            raise ValueError("Expected one prefill followed by single-token steps")
        shape = (batch, length, layer.num_heads, layer.head_dim)
        q = layer.c_q(x).view(shape)
        k = layer.c_k(x).view(shape)
        v = layer.lambdas[0] * layer.c_v(x).view(shape)
        if ve is not None:
            v = v + layer.lambdas[1] * ve.view(shape)
        q = rotate_at(layer.rotary, F.rms_norm(q, (layer.head_dim,)), used)
        k = rotate_at(layer.rotary, F.rms_norm(k, (layer.head_dim,)), used)
        if keys is None:
            cache_shape = (batch, layer.num_heads, capacity, layer.head_dim)
            keys = k.new_empty(cache_shape)
            values = v.new_empty(cache_shape)
        keys[:, :, used:end].copy_(k.transpose(1, 2))
        values[:, :, used:end].copy_(v.transpose(1, 2))
        # During decode the single query can see every initialized cache slot.
        y = F.scaled_dot_product_attention(q.transpose(1, 2), keys[:, :, :end],
                                           values[:, :, :end], is_causal=(used == 0))
        used = end
        return layer.c_proj(y.transpose(1, 2).contiguous().view(batch, length, width))

    return forward


@contextmanager
def answer_cache(model, capacity):
    # LocalVintageSurveyer serializes calls on this model. Restore the
    # author's forward methods even when generation fails.
    with ExitStack() as stack:
        for block in model.blocks:
            layer = block.attn
            if layer is None:
                continue
            layer.forward = cached_attention(layer, capacity)
            stack.callback(delattr, layer, "forward")
        yield


@torch.inference_mode()
def verify_cache(model):
    device = model.embed.weight.device
    ids = torch.tensor([[15496, 11, 995, 0, 198, 32]], device=device)
    expected = [model(ids[:, :n])[0, -1].clone() for n in (4, 5, 6)]
    with answer_cache(model, ids.size(1)):
        for chunk, ref in zip((ids[:, :4], ids[:, 4:5], ids[:, 5:]), expected):
            actual = model(chunk)[0, -1]
            torch.testing.assert_close(actual, ref, rtol=0.002, atol=0.005,
                                       msg="Chrono KV-cache and full-forward logits differ")


class ChronoGPTSurveyer(LocalVintageSurveyer):
    context = 1792

    def __init__(self, modelDir, logger, max_new_tokens=12, device="cuda", use_cache=True,
                 temperature=0.0, seed=None, trace_full=False, *,
                 mode="distribution", numeric_min=-10, numeric_max=100,
                 statistic="mean", numeric_mass_threshold=0.0,
                 answer_prefix="My estimate of annual inflation in percent is", debug=True):
        super().__init__((date(y, 12, 31) for y in range(1999, 2025)), logger)
        if not 1 <= max_new_tokens < self.context:
            raise ValueError("Invalid generation budget")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose cpu or cuda")
        self.temperature = float(temperature)
        if not 0.0 <= self.temperature < float("inf"):
            raise ValueError("temperature must be finite and nonnegative")
        self.seed = seed
        self.trace_full = trace_full
        self.use_cache = use_cache
        self.root = Path(modelDir)
        self.max_new_tokens = max_new_tokens
        folder = self.root / "tokenizer"
        backend = Tokenizer(models.BPE.from_file(str(folder / "vocab.json"),
                                                 str(folder / "merges.txt")))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,
                                                 eos_token="<|endoftext|>",
                                                 model_max_length=self.context)
        if (self.tokenizer.encode("Hello", add_special_tokens=False) != [15496]
                or self.tokenizer.vocab_size != 50257 or self.tokenizer.eos_token_id != 50256):
            raise ValueError(f"Invalid GPT-2 vocabulary or merges in {folder}")
        self.model = None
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
        folder = self.root / str(cutoff.year)
        if not (folder / "revision.txt").is_file():
            raise FileNotFoundError(f"Run download_chrono.py --years {cutoff.year} first")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in the current Python interpreter")
        architecture = load_architecture(folder / "ChronoGPT_instruct.py")
        config = json.loads((folder / "config.json").read_text())
        with torch.device("meta"):
            model = architecture(**config)
        weights = torch.load(folder / "pytorch_model.bin", map_location="cpu",
                             weights_only=True, mmap=True)
        model.load_state_dict(weights, strict=True, assign=True)
        # Nonpersistent rotary buffers aren't in the checkpoint.
        for block in model.blocks:
            rotary = block.attn.rotary
            rotary.max_seq_len = self.context
            rotary._create_buffers(device="cpu")
        # Transfer one parameter at a time. Keep the original FP32 for any
        # weight that cannot be represented by finite FP16 values.
        storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        for name, param in list(model.named_parameters()):
            stored = param.detach().to(device=self.device, dtype=storage_dtype)
            if not torch.isfinite(stored).all().item():
                stored = param.detach().to(device=self.device, dtype=torch.float32)
                if not torch.isfinite(stored).all().item():
                    raise ArithmeticError(f"Non-finite checkpoint parameter: {name} in {folder}")
            parent_name, _, field = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            setattr(parent, field, torch.nn.Parameter(stored, requires_grad=False))
        # Parameters are already on the requested device. Move rotary buffers
        # without rounding them and retain the chosen storage dtype per layer.
        self.model = model.to(device=self.device).eval()
        if self.mode == "free" and self.use_cache:
            verify_cache(self.model)
        return f"manelalab/chrono-gpt-instruct-v1-{cutoff.year}1231", (folder / "revision.txt").read_text().strip()

    def _unload(self):
        self.model = None
        self.last_distribution = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _numeric_tokens(self):
        """Map single-token integer spellings to values (including whitespace variants).

        Scan once per tokenizer so alternate token spellings are not lost.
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
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            raise ValueError("Empty ChronoGPT prompt")
        inputs = torch.tensor([tokens], device=self.model.embed.weight.device, dtype=torch.long)
        limit = self.context
        if inputs.shape[1] + 1 > limit:
            raise ValueError(f"{inputs.shape[1]} prompt + 1 reserved > {limit}")
        self.last_distribution = None
        # Exactly one forward pass. Normalize over the real tokenizer vocabulary,
        # not padded output rows. Do not apply temperature/top-p to these logits.
        started = perf_counter()
        with torch.autocast(device_type=self.device.type, enabled=False):
            logits = self.model(inputs)[0, -1].float()
        vocab_ids = sorted(set(self.tokenizer.get_vocab().values()))
        if not vocab_ids or vocab_ids[-1] >= logits.numel():
            raise ValueError("ChronoGPT tokenizer and model vocabulary sizes are incompatible")
        valid_ids = torch.tensor(vocab_ids, device=logits.device, dtype=torch.long)
        valid_logits = logits.index_select(0, valid_ids)
        if not torch.isfinite(valid_logits).all().item():
            raise ArithmeticError(f"Non-finite ChronoGPT logits on {self.device}")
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
            f"ChronoGPT numeric: mean={mean:.4f}, median={median}, mode={mode}, "
            f"std={std:.4f}, mass={mass:.6g}, log_mass={log_mass:.4f}, "
            f"coverage={len(distribution)}/{self.numeric_max-self.numeric_min+1}, "
            f"prompt_tokens={inputs.shape[1]}, seconds={perf_counter()-started:.3f}")
        if self.debug:
            self.logger.logDebug(f"ChronoGPT missing candidates: {result['missing_values']}")
            self.logger.logDebug("ChronoGPT top numerical answers: " + repr(
                sorted(distribution.items(), key=lambda item: item[1], reverse=True)[:10]))
            self.logger.logDebug("ChronoGPT numerical distribution: " + repr(distribution))
        if self.numeric_mass_threshold > 0 and log_mass < math.log(self.numeric_mass_threshold):
            raise ValueError(f"ChronoGPT numerical mass {mass:.6g} below threshold {self.numeric_mass_threshold}")
        return result

    def _format_prompt(self, system_prompt, prompt):
        context, marker, question = prompt.rpartition("Your task:")
        if not marker:
            # Support the same plain-question inputs as PIT's demo.
            context, question = "", prompt
        question = question.strip().removesuffix("Answer:").rstrip()
        if not question:
            raise ValueError("Empty survey question")
        body = "\n\n".join(part for part in (context.strip(), question) if part)
        return (f"\n\n### Instruction:\n{system_prompt.strip()}"
                f"\n\n### Input:\n{body}"
                f"\n\n### Response:\n{self.answer_prefix}")

    def _answer(self, system_prompt, prompt):
        text = self._format_prompt(system_prompt, prompt)
        if self.mode == "distribution":
            self.last_distribution = None
            result = self._numeric_distribution(text)
            return f"{round(result[self.statistic], 4)}%"
        return self._generate_free(text)

    @torch.inference_mode()
    def _generate_free(self, text):
        if self.debug:
            print(f"Real prompt: {text}")

        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            raise ValueError("ChronoGPT tokenizer returned no IDs for a nonempty prompt")
        if len(tokens) + self.max_new_tokens > self.context:
            raise ValueError(f"{len(tokens)} input + {self.max_new_tokens} answer tokens > {self.context}")
        inputs = torch.tensor([tokens], device=self.model.embed.weight.device, dtype=torch.long)
        generator = None
        if self.seed is not None and self.temperature > 0:
            generator = torch.Generator(device=inputs.device).manual_seed(self.seed)
        generated = []
        survey_stop = None
        answer = None
        stop = "token_limit"
        started = perf_counter()
        with ExitStack() as resources:
            if self.use_cache:
                resources.enter_context(answer_cache(self.model, len(tokens) + self.max_new_tokens))
            for step in range(self.max_new_tokens):
                # The checkpoint has padded output rows beyond the actual GPT-2 vocabulary.
                with torch.autocast(device_type=self.device.type, enabled=False):
                    logits = self.model(inputs)[0, -1, :self.tokenizer.vocab_size]
                if not torch.isfinite(logits).all().item():
                    raise ArithmeticError(
                        f"Non-finite ChronoGPT logits with FP32 activations on {self.device}; "
                        f"generation step {step + 1}, input length {inputs.shape[1]}, "
                        f"NaN={logits.isnan().sum().item()}, Inf={logits.isinf().sum().item()}"
                    )
                if self.temperature == 0:
                    token = logits.argmax().item()
                else:
                    scores = logits.float()
                    probs = torch.softmax((scores - scores.max()) / self.temperature, dim=-1)
                    token = torch.multinomial(probs, 1, generator=generator).item()
                if token == self.tokenizer.eos_token_id:
                    stop = "EOS"
                    break
                generated.append(token)
                raw = self.tokenizer.decode(
                    generated, clean_up_tokenization_spaces=False
                )

                if survey_stop is None:
                    if any(marker in raw for marker in ("###", "___", "|")):
                        survey_stop = "new_section"
                    else:
                        match = SURVEY_PERCENT.search(raw)
                        if match:
                            value = match["value"].replace("−", "-").replace(",", ".")
                            answer = f"{value}%"
                            survey_stop = "percentage"
                    if survey_stop and not self.trace_full:
                        stop = survey_stop
                        break
                next_token = inputs.new_tensor([[token]])
                inputs = next_token if self.use_cache else torch.cat((inputs, next_token), dim=1)

        raw = self.tokenizer.decode(generated, clean_up_tokenization_spaces=False)
        prefix12 = self.tokenizer.decode(generated[:12], clean_up_tokenization_spaces=False)
        self.logger.logDebug(
            f"ChronoGPT temperature={self.temperature}, seed={self.seed}, cache={self.use_cache}, "
            f"input={len(tokens)}, generated_tokens={len(generated)}, trace_full={self.trace_full}, "
            f"seconds={perf_counter() - started:.3f}, stop={stop}, survey_stop={survey_stop or stop}, "
            f"answer={answer!r}, prefix12={prefix12!r}, generated={raw!r}"
        )
        print(f'Real raw answer: {raw}')
        if answer is None:
            raise ValueError(f"ChronoGPT: invalid survey answer ({survey_stop or stop}): {raw!r}")
        return answer
