import gc
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from SurveyLogic.Surveyers.LocalModelSurveyers.LocalVintageSurveyer import LocalVintageSurveyer


class DatedGPTSurveyer(LocalVintageSurveyer):
    def __init__(self, modelDir, logger):
        super().__init__((date(y, 12, 31) for y in range(2013, 2024)), logger)
        self.root = Path(modelDir)
        self.model = None
        self.tokenizer = None
        self.letters = "ABCDEFGHIJKLMN"
        self.label_ids = None

    def _load(self, cutoff):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the PyTorch installation and GPU driver.")
        folder = self.root / str(cutoff.year)
        receipt = folder / "revision.txt"
        if not receipt.is_file():
            raise FileNotFoundError(f"Download vintage {cutoff.year} first: {folder}")

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        ids = []
        for letter in self.letters:
            tokens = self.tokenizer.encode(letter, add_special_tokens=False)
            if len(tokens) != 1 or self.tokenizer.decode(tokens).strip() != letter:
                raise ValueError(f"Single-token answer unavailable for {letter}: {tokens}")
            ids.append(tokens[0])
        self.label_ids = torch.tensor(ids, device="cuda")
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).to("cuda").eval()
        return f"datedgpt/datedgpt-{cutoff.year}-instruct", receipt.read_text().strip()

    def _unload(self):
        self.model = self.tokenizer = self.label_ids = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _answer(self, system_prompt, prompt):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

        rendered = rendered.rstrip() + 'My estimate of inflation over the next 12 month is '

        inputs = self.tokenizer(
            rendered, return_tensors="pt", add_special_tokens=False, truncation=False,
        ).to("cuda")

        #print('Model: ', self.model.config._name_or_path)
        #print('Tokens: ', inputs['input_ids'].shape[-1])
        #print(self.tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=False))

        output = self.model.generate(**inputs, max_new_tokens=12, do_sample=True,
                        temperature = 0.7,
                                    top_k=0,
                                     top_p=1.0,
                        eos_token_id=self.tokenizer.eos_token_id,
                        pad_token_id=self.tokenizer.eos_token_id)

        n = inputs.input_ids.shape[1]
        answer = self.tokenizer.decode(output[0, n:], skip_special_tokens=True)
        #print('=====LLM answer begins')
        #print(answer)
        #print('=====LLM answer ends')

        return answer

        limit = self.model.config.max_position_embeddings
        if n + 1 > limit:
            raise ValueError(f"Survey prompt: {n} tokens + 1 answer token > {limit}")
        logits = self.model(**encoded, use_cache=False).logits[0, -1]
        scores = logits.index_select(0, self.label_ids)
        if not torch.isfinite(scores).all().item():
            raise ArithmeticError("Non-finite answer logits")

        print('[[[[[[[[[[[[[')
        print(scores)
        print('[[[[[[[[[[[[[')

        return self.letters[scores.argmax().item()]
