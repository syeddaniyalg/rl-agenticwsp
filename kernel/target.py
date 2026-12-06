import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from kernel.edits import LowRankEdits, factor_rank
from kernel.prompting import PromptEncoder
from kernel.targets import get_adapter

SITES = ("output", "mlp_input")
MAX_READ_ELEMENTS = 16_000_000
MAX_PROMPTS = 128


class Target:
    def __init__(self, name: str, path: Path, device: str, dtype: torch.dtype, rank: int, answer_tokens: int, batch_size: int):
        self.name = name
        self.device = torch.device(device)
        self.rank = rank
        self.answer_tokens = answer_tokens
        self.batch_size = batch_size
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map={"": device}).eval()
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.prompts = PromptEncoder(self.tokenizer)
        self.adapter = get_adapter(self.model)
        self.parameters = dict(self.model.named_parameters())
        self.editable = self.adapter.editable_modules(self.model)
        self.shapes = {name: tuple(module.weight.shape) for name, module in self.editable.items()}
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        self.stop_ids = stop_token_ids(self.model, self.tokenizer)
        self.active: LowRankEdits | None = None
        for name, module in self.editable.items():
            module.register_forward_hook(self.edit_hook(name))

    def edit_hook(self, name: str):
        def hook(module, inputs, output):
            change = self.active.output_change(name, inputs[0]) if self.active is not None else None
            return None if change is None else output + change.to(output.dtype)
        return hook

    def new_edits(self) -> LowRankEdits:
        return LowRankEdits(self.shapes, self.rank, self.device)

    @contextmanager
    def using(self, edits: LowRankEdits | None):
        previous, self.active = self.active, edits
        try:
            yield
        finally:
            self.active = previous

    def describe(self, full: bool = False) -> dict:
        info = {
            "model": self.name,
            "architecture": self.adapter.describe(self.model),
            "tied_embeddings": self.adapter.tied_embeddings(self.model),
            "editable": {name: list(shape) for name, shape in self.shapes.items()},
            "edit_rank": self.rank,
        }
        if full:
            info["parameters"] = {name: [list(p.shape), str(p.dtype).removeprefix("torch.")] for name, p in self.parameters.items()}
        return info

    def read_weight(self, name: str, rows, edits: LowRankEdits) -> torch.Tensor:
        if name not in self.parameters:
            raise KeyError(f"Unknown weight '{name}'. Use inspect_model(full=True) to list all weight names.")
        weight = self.parameters[name].detach()
        selected = weight if rows is None else weight[rows]
        if selected.numel() > MAX_READ_ELEMENTS:
            raise ValueError(f"'{name}' has {selected.numel()} elements; read at most {MAX_READ_ELEMENTS} at once by passing rows.")
        selected = selected.float()
        if name in edits.factors:
            delta = edits.delta(name)
            selected = selected + (delta if rows is None else delta[rows])
        return selected.cpu().clone()

    def token_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def answers(self, codes: list[str], texts: list[str], edits: LowRankEdits | None) -> list[str]:
        prompts = [self.prompts.prompt_ids(codes, text) for text in check_texts(texts)]
        with self.using(edits):
            return [answer for chunk in chunks(prompts, self.batch_size) for answer in self.greedy(chunk)]

    def activations(self, codes: list[str], texts: list[str], layer: int, site: str, edits: LowRankEdits | None) -> torch.Tensor:
        module, use_input = self.site_module(layer, site)
        prompts = [self.prompts.prompt_ids(codes, text) for text in check_texts(texts)]
        rows = []
        with self.using(edits):
            for chunk in chunks(prompts, self.batch_size):
                rows.append(self.capture(module, use_input, chunk))
        return torch.cat(rows)

    def evaluate(self, codes: list[str], examples: list[dict], edits: LowRankEdits | None) -> dict:
        prompts = [self.prompts.prompt_ids(codes, example["text"]) for example in examples]
        targets = [self.prompts.answer_ids(example["code"]) for example in examples]
        with self.using(edits):
            losses = [loss for start in range(0, len(prompts), self.batch_size)
                      for loss in self.answer_losses(prompts[start:start + self.batch_size], targets[start:start + self.batch_size])]
            outputs = [answer for chunk in chunks(prompts, self.batch_size) for answer in self.greedy(chunk)]
        correct = [output == example["code"] for output, example in zip(outputs, examples)]
        return {"loss": sum(losses) / len(losses), "accuracy": sum(correct) / len(correct), "outputs": outputs}

    def edit_stats(self, edits: LowRankEdits) -> dict:
        names = list(edits.factors)
        if not names:
            return {"matrices": 0, "relative_norm": 0.0, "fraction_changed": 0.0, "effective_rank": {}}
        deltas = [edits.delta(name) for name in names]
        delta_norm = sum(float(delta.pow(2).sum()) for delta in deltas)
        weight_norm = sum(float(self.parameters[name].float().pow(2).sum()) for name in names)
        changed = sum(int(torch.count_nonzero(delta)) for delta in deltas)
        total = sum(p.numel() for p in self.parameters.values())
        return {
            "matrices": len(names),
            "relative_norm": math.sqrt(delta_norm / weight_norm),
            "fraction_changed": changed / total,
            "effective_rank": {name: factor_rank(*edits.factors[name]) for name in names},
        }

    def memory_gb(self) -> float | None:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 1024 ** 3
        if self.device.type == "mps":
            return torch.mps.current_allocated_memory() / 1024 ** 3
        return None

    def site_module(self, layer: int, site: str):
        layers = self.adapter.layers(self.model)
        if site not in SITES:
            raise ValueError(f"site must be one of {SITES}, got '{site}'.")
        if not -len(layers) <= layer < len(layers):
            raise IndexError(f"layer must be in [0, {len(layers) - 1}], got {layer}.")
        index = layer % len(layers)
        if site == "output":
            return layers[index], False
        inside = set(map(id, layers[index].modules()))
        return next(module for module in self.editable.values() if id(module) in inside), True

    def capture(self, module, use_input: bool, sequences: list[list[int]]) -> torch.Tensor:
        captured = []

        def hook(mod, inputs, output):
            value = inputs[0] if use_input else output
            captured.append(value[0] if isinstance(value, tuple) else value)

        handle = module.register_forward_hook(hook)
        try:
            self.hidden(sequences)
        finally:
            handle.remove()
        rows = torch.arange(len(sequences), device=self.device)
        last = torch.tensor([len(sequence) - 1 for sequence in sequences], device=self.device)
        return captured[0][rows, last].float().cpu()

    def greedy(self, prompts: list[list[int]]) -> list[str]:
        generated: list[list[int]] = [[] for _ in prompts]
        live = list(range(len(prompts)))
        for _ in range(self.answer_tokens):
            if not live:
                break
            tokens = self.last_logits([prompts[i] + generated[i] for i in live]).argmax(dim=-1).tolist()
            for index, token in zip(list(live), tokens):
                if token in self.stop_ids:
                    live.remove(index)
                else:
                    generated[index].append(token)
        return [self.tokenizer.decode(tokens).strip() for tokens in generated]

    def answer_losses(self, prompts: list[list[int]], targets: list[list[int]]) -> list[float]:
        hidden = self.hidden([prompt + target for prompt, target in zip(prompts, targets)])
        losses = []
        for row, (prompt, target) in enumerate(zip(prompts, targets)):
            positions = torch.arange(len(prompt) - 1, len(prompt) + len(target) - 1, device=self.device)
            logits = self.adapter.logits(self.model, hidden[row, positions]).float()
            losses.append(float(F.cross_entropy(logits, torch.tensor(target, device=self.device))))
        return losses

    def last_logits(self, sequences: list[list[int]]) -> torch.Tensor:
        hidden = self.hidden(sequences)
        rows = torch.arange(len(sequences), device=self.device)
        last = torch.tensor([len(sequence) - 1 for sequence in sequences], device=self.device)
        return self.adapter.logits(self.model, hidden[rows, last]).float()

    @torch.no_grad()
    def hidden(self, sequences: list[list[int]]) -> torch.Tensor:
        ids, mask = self.padded(sequences)
        return self.adapter.hidden_states(self.model, ids, mask)

    def padded(self, sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        length = max(len(sequence) for sequence in sequences)
        ids = torch.full((len(sequences), length), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(sequences), length), dtype=torch.long)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = torch.tensor(sequence)
            mask[row, :len(sequence)] = 1
        return ids.to(self.device), mask.to(self.device)


def stop_token_ids(model, tokenizer) -> set[int]:
    configured = model.generation_config.eos_token_id
    ids = set(configured) if isinstance(configured, (list, tuple)) else {configured}
    ids.add(tokenizer.eos_token_id)
    return {token for token in ids if token is not None}


def check_texts(texts) -> list[str]:
    texts = [texts] if isinstance(texts, str) else list(texts)
    if not texts or len(texts) > MAX_PROMPTS or not all(isinstance(text, str) for text in texts):
        raise ValueError(f"prompts must be a non-empty list of at most {MAX_PROMPTS} strings.")
    return texts


def chunks(items: list, size: int) -> list[list]:
    return [items[start:start + size] for start in range(0, len(items), size)]
