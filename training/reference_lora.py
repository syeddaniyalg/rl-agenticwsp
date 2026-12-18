import math

import torch
import torch.nn.functional as F

from data.task import Task
from kernel.edits import LowRankEdits
from kernel.target import Target


def examples_of(items) -> list[dict]:
    return [{"text": item.text, "code": item.code} for item in items]


def task_codes(task: Task) -> list[str]:
    return sorted(task.codes.values())


def layer_of(name: str) -> int:
    return int(name.split(".layers.")[1].split(".")[0])


def lora_edits(target: Target, generator: torch.Generator, layers: list[int] | None = None) -> LowRankEdits:
    edits = target.new_edits()
    shapes = {name: shape for name, shape in target.shapes.items() if layers is None or layer_of(name) in layers}
    if not shapes:
        raise ValueError(f"No editable weights in layers {layers}.")
    for name, (out_dim, in_dim) in shapes.items():
        down = torch.randn(in_dim, target.rank, generator=generator) / math.sqrt(in_dim)
        up = torch.zeros(out_dim, target.rank)
        edits.factors[name] = (up.to(target.device).requires_grad_(), down.to(target.device).requires_grad_())
    return edits


def frozen_copy(target: Target, edits: LowRankEdits) -> LowRankEdits:
    copy = target.new_edits()
    copy.factors = {name: (u.detach().clone(), v.detach().clone()) for name, (u, v) in edits.factors.items()}
    return copy


def support_loss(target: Target, codes: list[str], examples: list[dict]) -> torch.Tensor:
    prompts = [target.prompts.prompt_ids(codes, example["text"]) for example in examples]
    answers = [target.prompts.answer_ids(example["code"]) for example in examples]
    ids, mask = target.padded([prompt + answer for prompt, answer in zip(prompts, answers)])
    hidden = target.adapter.hidden_states(target.model, ids, mask)
    losses = []
    for row, (prompt, answer) in enumerate(zip(prompts, answers)):
        positions = torch.arange(len(prompt) - 1, len(prompt) + len(answer) - 1, device=target.device)
        logits = target.adapter.logits(target.model, hidden[row, positions]).float()
        losses.append(F.cross_entropy(logits, torch.tensor(answer, device=target.device)))
    return torch.stack(losses).mean()


def train_lora(target: Target, task: Task, learning_rate: float, checkpoints: list[int], generator: torch.Generator,
               layers: list[int] | None = None):
    codes, examples = task_codes(task), examples_of(task.few_shot)
    edits = lora_edits(target, generator, layers)
    optimizer = torch.optim.Adam([factor for pair in edits.factors.values() for factor in pair], lr=learning_rate)
    with target.using(edits):
        for step in range(1, max(checkpoints) + 1):
            loss = support_loss(target, codes, examples)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step in checkpoints:
                yield step, loss.item(), frozen_copy(target, edits)


def score_edits(target: Target, task: Task, edits: LowRankEdits, base_loss: float) -> dict:
    codes = task_codes(task)
    edited = target.evaluate(codes, examples_of(task.held_out), edits)
    result = {"steps": 0, "errors": 0, "edit": target.edit_stats(edits)}
    if not math.isfinite(edited["loss"]):
        return {**result, "valid": False, "failure": "non_finite", "reward": None}
    support = target.evaluate(codes, examples_of(task.few_shot), edits)
    return {**result, "valid": True, "failure": None, "reward": base_loss - edited["loss"], "loss": edited["loss"],
            "accuracy": edited["accuracy"], "support_loss": support["loss"], "support_accuracy": support["accuracy"]}
