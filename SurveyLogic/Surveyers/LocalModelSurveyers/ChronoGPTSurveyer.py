from contextlib import contextmanager, ExitStack
from time import perf_counter
import gc
import json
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
from SurveyLogic.Surveyers.LocalModelSurveyers.NumericProbabilityScorer import (
    DEFAULT_ANSWER_PREFIX, FullForwardBackend, 
    NumericProbabilityScorer, select_backend, tree_layout,
)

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


class ChronoPrefixBackend(FullForwardBackend):
    """Chrono-specific immutable shared-prefix KV adapter.

    Reuses the author's attention equations from cached_attention above.
    A suffix batch sees the whole prompt and only its own causal prefix.
    The original attention is restored on exit, even after an exception.
    """
    def __init__(self, model, forward, device, batch_size):
        super().__init__(forward, device, batch_size)
        self.model = model
        self.name = "chrono_prefix_cache"
        self.resources = None

    def __enter__(self):
        self.resources = ExitStack()
        try:
            for block in self.model.blocks:
                layer = block.attn
                if layer is None:
                    continue
                original = layer.forward
                had_instance_forward = "forward" in layer.__dict__
                layer.forward = self._attention(layer)
                if had_instance_forward:
                    self.resources.callback(setattr, layer, "forward", original)
                else:
                    self.resources.callback(delattr, layer, "forward")
        except BaseException:
            self.resources.close()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.resources.close()
        finally:
            super().__exit__(*exc)

    @staticmethod
    def _attention(layer):
        prefix_k = prefix_v = None
        prefix_len = 0

        def forward(x, ve):
            nonlocal prefix_k, prefix_v, prefix_len
            batch, length, width = x.shape
            offset = prefix_len
            shape = (batch, length, layer.num_heads, layer.head_dim)
            q = layer.c_q(x).view(shape)
            k = layer.c_k(x).view(shape)
            v = layer.lambdas[0] * layer.c_v(x).view(shape)
            if ve is not None:
                v = v + layer.lambdas[1] * ve.view(shape)
            q = rotate_at(layer.rotary, F.rms_norm(q, (layer.head_dim,)), offset)
            k = rotate_at(layer.rotary, F.rms_norm(k, (layer.head_dim,)), offset)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if prefix_k is None:
                if batch != 1:
                    raise ValueError("Chrono prefill must have batch size one")
                prefix_k, prefix_v, prefix_len = k, v, length
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                keys = torch.cat((prefix_k.expand(batch, -1, -1, -1), k), dim=2)
                vals = torch.cat((prefix_v.expand(batch, -1, -1, -1), v), dim=2)
                mask = None
                if length > 1:
                    mask = (torch.arange(prefix_len + length, device=x.device)[None, :]
                            <= prefix_len + torch.arange(length, device=x.device)[:, None])
                y = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask,
                                                   is_causal=False)
            return layer.c_proj(y.transpose(1, 2).contiguous().view(batch, length, width))
        return forward

    def suffix_logits(self, rows):
        ids = torch.tensor(rows, device=self.device, dtype=torch.long)
        self.forward_passes += 1
        return self.forward(ids).clone()


class ChronoTreeBackend(ChronoPrefixBackend):
    """Packed continuation tree using Chrono's native attention equations."""
    def __init__(self, model, forward, device, batch_size):
        super().__init__(model, forward, device, batch_size)
        self.name = "chrono_packed_trie"
        self.positions = None
        self.tree_mask = None

    def _attention(self, layer):
        prefix_k = prefix_v = None
        prefix_len = 0

        def forward(x, ve):
            nonlocal prefix_k, prefix_v, prefix_len
            batch, length, width = x.shape
            if batch != 1:
                raise ValueError("Packed tree expects batch size one")
            shape = (batch, length, layer.num_heads, layer.head_dim)
            q = layer.c_q(x).view(shape)
            k = layer.c_k(x).view(shape)
            v = layer.lambdas[0] * layer.c_v(x).view(shape)
            if ve is not None:
                v = v + layer.lambdas[1] * ve.view(shape)
            q = F.rms_norm(q, (layer.head_dim,))
            k = F.rms_norm(k, (layer.head_dim,))
            if prefix_k is None:
                q = rotate_at(layer.rotary, q, 0)
                k = rotate_at(layer.rotary, k, 0)
            else:
                if self.positions is None or self.tree_mask is None:
                    raise RuntimeError("Missing packed tree layout")
                pos = self.positions[0]
                cos = layer.rotary.cos.index_select(0, pos)[None, :, None, :]
                sin = layer.rotary.sin.index_select(0, pos)[None, :, None, :]
                def rotate(t):
                    a,b = t.float().chunk(2,dim=-1)
                    return torch.cat((a*cos+b*sin,b*cos-a*sin),dim=-1).type_as(t)
                q,k = rotate(q),rotate(k)
            q,k,v = q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
            if prefix_k is None:
                prefix_k,prefix_v,prefix_len = k,v,length
                y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
            else:
                keys = torch.cat((prefix_k,k),dim=2)
                vals = torch.cat((prefix_v,v),dim=2)
                y = F.scaled_dot_product_attention(q,keys,vals,
                    attn_mask=self.tree_mask,is_causal=False)
            return layer.c_proj(y.transpose(1,2).contiguous().view(batch,length,width))
        return forward

    def tree_logits(self, prefixes):
        nodes,index,ids,self.positions,self.tree_mask = tree_layout(
            prefixes,len(self.prompt_ids),self.device)
        self.forward_passes += 1
        try:
            logits = self.forward(ids)
            if logits.shape[:2] != (1,len(nodes)):
                raise RuntimeError("Unexpected Chrono packed logits shape")
            return index,logits[0]
        finally:
            self.positions = self.tree_mask = None


class ChronoGPTSurveyer(LocalVintageSurveyer):
    context = 1792

    def __init__(self, modelDir, logger, max_new_tokens=12, device="cuda", use_cache=True,
                 temperature=0.0, seed=None, trace_full=False, *,
                 mode="distribution", numeric_min=-10, numeric_max=100,
                 statistic="mean", numeric_mass_threshold=0.0,
                 answer_prefix=DEFAULT_ANSWER_PREFIX, debug=True,
                 scoring_batch_size=4, scoring_backend="auto", scoring_full_batch_size=1,
                 save_embedding=False, save_numeric_distribution=False, fixedYears: list[int]):
        years = fixedYears if len(fixedYears) > 0 else range(1999, 2025)
        super().__init__((date(y, 12, 31) for y in years), logger)
        self.save_embedding = bool(save_embedding)
        self.save_numeric_distribution = bool(save_numeric_distribution)
        if mode == "free" and (self.save_embedding or self.save_numeric_distribution):
            raise ValueError("Saving embeddings/distributions requires distribution mode")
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
        self._scoring_cache_ok = None
        self._scoring_tree_ok = None
        self.numeric_scorer.last_distribution = None
        self.model = None
        self.last_distribution = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _forward_logits(self, ids):
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self.model(ids)

    @torch.inference_mode()
    def _numeric_distribution(self, text):
        self.last_distribution = None
        self.numeric_scorer.last_distribution = None
        device = self.model.embed.weight.device
        def full():
            return FullForwardBackend(self._forward_logits, device, self.scoring_full_batch_size)
        def fast():
            return ChronoPrefixBackend(self.model, self._forward_logits,
                                       device, self.scoring_batch_size)
        def tree():
            return ChronoTreeBackend(self.model, self._forward_logits,
                                     device, self.scoring_batch_size)
        backend = (select_backend(self, text, fast, full, self.context, tree_factory=tree)
                   if self.use_cache else full())
        try:
            return self.numeric_scorer.score(
                self.tokenizer, text, backend, self.context, self.logger, "ChronoGPT",
                embedding_model=self.model if self.save_embedding else None)
        finally:
            self.last_distribution = self.numeric_scorer.last_distribution

    def _format_prompt(self, system_prompt, prompt):
        # Preserve the exact same user body as PIT and DatedGPT.
        return (f"\n\n### Instruction:\n{system_prompt.strip()}"
                f"\n\n### Input:\n{prompt.strip()}"
                f"\n\n### Response:\n{self.answer_prefix}")

    def _answer(self, system_prompt, prompt):
        text = self._format_prompt(system_prompt, prompt)
        if self.mode != "free":
            self.last_distribution = None
            result = self._numeric_distribution(text)
            return str(round(result[self.statistic], 4))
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
