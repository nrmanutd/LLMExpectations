import gc
from datetime import date
from pathlib import Path

import torch

from .chrono_reference import load_year_weights
from ..LocalVintageSurveyer import LocalVintageSurveyer


class ChronoGPTSurveyer2(LocalVintageSurveyer):
    def __init__(self, modelDir, logger, max_new_tokens=8, device="cuda", temperature=0.0):
        super().__init__((date(y, 12, 31) for y in range(2013, 2025)), logger)
        self.root = Path(modelDir)
        self.max_new_tokens = max_new_tokens
        self.requested_device = device
        self.model = self.tokenizer = self.extract_response = None
        self.temperature = temperature

    def _load(self, cutoff):
        repo = f"manelalab/chrono-gpt-instruct-v1-{cutoff.year}1231"
        revision = (self.root / str(cutoff.year) / "revision.txt").read_text().strip()
        self.model, self.tokenizer, self.device, self.extract_response = load_year_weights(
            repo, self.root, self.requested_device)
        self.logger.logDebug(f"ChronoGPT author inference, device={self.device}")
        return repo, revision

    def _unload(self):
        self.model = self.tokenizer = self.extract_response = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _answer(self, system_prompt, prompt):
        context, marker, question = prompt.rpartition("Your task:")
        if not marker:
            raise ValueError("Не найден блок 'Your task:'")

        user_input = (
            "\n\n### Instruction:\n"
            f"{system_prompt.strip()}\n\n"
            "### Input:\n"
            f"{context.strip()}\n\n"
            "By what percentage do you think prices "
            "will change over the next 12 months?\n\n"
            "### Response:\n"
            "Expected inflation (%):"
        )

        encoded = self.tokenizer.encode(
            user_input,
            allowed_special={"<|endoftext|>"}
        )

        idx = torch.tensor(
            encoded, dtype=torch.long,
            device=self.device
        ).unsqueeze(0)

        input_length = idx.shape[1]

        self.model.eval()

        with torch.no_grad():
            for _ in range(self.max_new_tokens):
                idx_cond = idx[:, -1792:]
                logits = self.model(idx_cond)[:, -1, :]

                if self.temperature > 0:
                    probs = torch.softmax(
                        logits / self.temperature, dim=-1
                    )
                    idx_next = torch.multinomial(
                        probs, num_samples=1
                    )
                else:
                    idx_next = torch.argmax(
                        logits, dim=-1, keepdim=True
                    )

                if idx_next.item() == 50256:
                    break

                idx = torch.cat((idx, idx_next), dim=1)

        response = self.tokenizer.decode(
            idx[0, input_length:].tolist()
        ).strip()

        self.logger.logDebug(
            f"ChronoGPT response={response!r}"
        )

        return response


