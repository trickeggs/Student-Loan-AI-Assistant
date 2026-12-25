"""Local-only Qwen inference. One worker owns the local base model.

Protocol: one UTF-8 JSON object per line over the parent process' pipes. Never
accept file paths over the protocol. It intentionally imports no web packages.
"""
from contextlib import redirect_stdout
from itertools import product
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("LOAN_MODELS", ROOT / "models")).resolve() / "Qwen3-4B-Instruct-2507"


def model_files_present():
    try:
        index = json.loads((BASE / "model.safetensors.index.json").read_bytes())
        expected = {f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)}
        return (set(index["weight_map"].values()) == expected and
                all((BASE / key).is_file() and (BASE / key).stat().st_size > 0 for key in
                    expected | {"config.json", "tokenizer_config.json", "generation_config.json", "tokenizer.json"}))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def ms(start):
    return round((perf_counter() - start) * 1000, 3)


def label_constraint(tokenizer, groups, offset):
    """Only limit syntax for the optional closed-label classification call.

    All combinations are available regardless of the current utterance, thread,
    or example. The model, not this trie, scores and selects the next token.
    """
    if (not isinstance(groups, list) or len(groups) != 2 or any(
            not isinstance(group, list) or not 1 <= len(group) <= 20 or
            any(not isinstance(s, str) or not s.isascii() or not s.isalpha() or len(s)>24
                for s in group) for group in groups)):
        raise ValueError("Invalid classification labels")
    paths = {}
    for labels in product(*groups):
        tokens = tokenizer.encode(" ".join(labels), add_special_tokens=False)
        for index, token in enumerate(tokens + [tokenizer.eos_token_id]):
            paths.setdefault(tuple(tokens[:index]), set()).add(token)
    allowed = {prefix: sorted(options) for prefix, options in paths.items()}

    def next_labels(batch_id, input_ids):
        return allowed[tuple(input_ids[offset:].tolist())]
    return next_labels


class Generator:
    def __init__(self):
        self.model = None
        self.count = 0
        self.load_ms = 0.0

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = os.environ.get("LOAN_DEVICE", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
        if device not in {"cuda", "cpu"}:
            raise ValueError("Expected auto, cuda or cpu")
        self.cuda = device == "cuda"
        if self.cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("CUDA with bfloat16 is unavailable. Start with --device cpu.")
        if not self.cuda:
            torch.set_num_threads(min(6, os.cpu_count() or 1))
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            BASE, dtype=torch.bfloat16, device_map={"": "cuda:0" if self.cuda else "cpu"},
            local_files_only=True, use_safetensors=True,
        ).eval()
        if any(p.device.type != device for p in self.model.parameters()):
            raise RuntimeError("unexpected model offload")

    def run(self, request):
        start = perf_counter()
        version = request["version"]
        if version != "base":
            raise ValueError("unknown model version")
        cold = self.model is None
        if cold:
            self.load()
            self.load_ms = ms(start)
        import torch
        if self.cuda:
            torch.cuda.synchronize()
        messages = [{"role": "system", "content": request["system"]},
                    {"role": "user", "content": request["user"]}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        batch = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        prompt_len = batch["input_ids"].shape[-1]
        limit = min(max(int(request["limit"]), 1), 1024)
        if prompt_len + limit > 8192:
            raise ValueError("input exceeds the demo context budget")
        options = {}
        if request.get("label_groups"):
            options["prefix_allowed_tokens_fn"] = label_constraint(self.tokenizer, request["label_groups"], prompt_len)
        with torch.inference_mode():
            if self.cuda:
                torch.cuda.reset_peak_memory_stats()
            t = perf_counter()
            token_ids = self.model.generate(
                **batch, max_new_tokens=limit, do_sample=False, temperature=None,
                top_p=None, top_k=None, pad_token_id=self.tokenizer.eos_token_id, **options,
            )[0][prompt_len:]
            if self.cuda:
                torch.cuda.synchronize()
            latency = ms(t)
            output = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            output_digest = hashlib.sha256(token_ids.cpu().numpy().tobytes()).hexdigest()
        if not output:
            raise RuntimeError("the local model returned empty text")
        self.count += 1
        return dict(text=output, requested_model=version, actual_model=BASE.name,
                    **({"output_schema":"two_labels"} if options else {}),
                    active_adapter=None, loaded_adapters=[], device=str(self.model.device),
                    gpu=torch.cuda.get_device_name() if self.cuda else None,
                    input_tokens=prompt_len, output_tokens=len(token_ids), latency_ms=latency,
                    model_load_ms=self.load_ms if cold else 0.0, switch_ms=0.0,
                    elapsed_ms=ms(start), worker_pid=os.getpid(), generation=self.count,
                    prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    tokens_sha256=output_digest, fallback=False,
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1) if self.cuda else 0,
                    peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1) if self.cuda else 0,
                    finish_reason="length" if len(token_ids) == limit else "stop")


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    engine = Generator()
    for line in sys.stdin.buffer:
        try:
            with redirect_stdout(sys.stderr):
                result = engine.run(json.loads(line))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            result = {"error": type(exc).__name__ + ": " + str(exc)[:400]}
        print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
