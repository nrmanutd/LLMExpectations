"""Drop-in DatedGPT subclass. The prompt is never truncated or reformatted.

For numeric scoring only: the final target token is read from the preceding
logits and never fed back. The model's positional limit stays unchanged.
"""
import torch

from .DatedGPTSurveyer import DatedGPTSurveyer
from .NumericProbabilityScorer import FullForwardBackend


class DatedGPTContextSurveyer(DatedGPTSurveyer):
    def __init__(self, *args, task_suffix=None, **kwargs):
        # Accept the previous optional argument without relying on task wording.
        super().__init__(*args, **kwargs)

    @torch.inference_mode()
    def _numeric_distribution(self, text):
        self.last_distribution = None
        self.numeric_scorer.last_distribution = None
        limit = int(self.model.config.max_position_embeddings)
        prompt_ids, paths = self.numeric_scorer.candidate_paths(
            self.tokenizer, text, add_special_tokens=False
        )
        n = len(prompt_ids)
        longest = max(map(len, paths.values()))
        if n + longest <= limit:
            return super()._numeric_distribution(text)

        # For a candidate [a,b,c], prefill gives P(a), and feeding [a,b]
        # gives P(b|a) and P(c|a,b). The last token is a label, not an input.
        required = n + longest - 1
        status = (f"DatedGPT: prompt={n}, candidate={longest}, "
                  f"max_input={required}, limit={limit}, "
                  f"vintage={getattr(self, '_active_cutoff', None)}")
        if required > limit:
            raise ValueError(f"{status}; shorten the release by at least "
                             f"{required - limit} token(s) and retokenize")
        self.logger.logDebug(status + "; exact fit, full_forward, unchanged prompt")

        # Use the reference backend only at this boundary. No packed branches,
        # no state changes to the shared scorer's normal backend selection.
        def forward(ids):
            if ids.shape[-1] > limit:
                raise ValueError(f"Actual input length {ids.shape[-1]} > {limit}")
            return self.model(input_ids=ids, use_cache=False).logits

        device = self.model.get_input_embeddings().weight.device
        backend = FullForwardBackend(forward, device, batch_size=1)
        # score() checks prompt + ALL labels, including the final target.
        # Its check thus counts one more than the physical input length.
        # This allowance applies only to score(); forward() enforces limit.
        try:
            return self.numeric_scorer.score(
                self.tokenizer, text, backend, limit + 1, self.logger,
                "DatedGPT", add_special_tokens=False,
                embedding_model=self.model if self.save_embedding else None,
            )
        finally:
            self.last_distribution = self.numeric_scorer.last_distribution
