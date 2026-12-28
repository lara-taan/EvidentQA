"""The answer generator: a small instruction-tuned language model, run on the CPU."""
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    """Greedy decoding: always take the most likely next token, so the same prompt gives the
    same answer. Every answer is saved at once, so an interrupted run can resume."""

    def __init__(self, model_cfg: dict, cache_dir: Path | None = None):
        self.cfg = model_cfg
        self.model = None                     # loaded only when a new answer is needed
        name = model_cfg["hf_id"].split("/")[-1]
        self.cache_file = Path(cache_dir) / f"generations_{name}.jsonl" if cache_dir else None
        self.cache: dict[str, dict] = {}
        if self.cache_file and self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row

    def load(self) -> None:
        where = {"revision": self.cfg["revision"]}
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["hf_id"], **where)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg["hf_id"], dtype=getattr(torch, self.cfg["dtype"]), **where).eval()

    def generate(self, messages: list[dict]) -> dict:
        """Return {"text", "seconds", "prompt_tokens", "new_tokens"}."""
        # The key covers everything that can change the answer.
        settings = [self.cfg["revision"], self.cfg["dtype"], self.cfg["max_new_tokens"], messages]
        key = hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.model is None:
            self.load()
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        prompt_tokens = inputs["input_ids"].shape[1]
        start = time.perf_counter()
        with torch.inference_mode():
            # The model's own defaults use sampling and a repetition penalty. Both are turned
            # off: the penalty would discourage copying words from the passages.
            output = self.model.generate(
                **inputs, max_new_tokens=self.cfg["max_new_tokens"], do_sample=False,
                temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
        new = output[0, prompt_tokens:]
        row = {"key": key, "text": self.tokenizer.decode(new, skip_special_tokens=True).strip(),
               "seconds": round(time.perf_counter() - start, 2),
               "prompt_tokens": prompt_tokens, "new_tokens": len(new)}
        self.cache[key] = row
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row
