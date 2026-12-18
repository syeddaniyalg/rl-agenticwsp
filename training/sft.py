import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from random import Random

import torch
from tqdm import tqdm

from editor.logprobs import token_logprobs
from editor.model import Editor, trainable_parameters


@dataclass(frozen=True)
class Demo:
    task: str
    layer: int
    reward: float
    ids: list[int]
    mask: list[int]

    @property
    def trained_tokens(self) -> int:
        return sum(self.mask[1:])


@dataclass(frozen=True)
class SftSettings:
    learning_rate: float
    warmup_fraction: float
    accumulation: int
    epochs: int
    max_grad_norm: float


def select_demos(records: list[dict], min_reward: float, per_task: int, rng: Random) -> list[Demo]:
    demos = []
    for record in records:
        good = [session for session in record["sessions"] if session["valid"] and session["reward"] > min_reward]
        chosen = rng.sample(good, min(per_task, len(good)))
        demos += [Demo(record["task"], session["layer"], session["reward"], session["ids"], session["mask"]) for session in chosen]
    return demos


def split_by_task(demos: list[Demo], fraction: float, rng: Random) -> tuple[list[Demo], list[Demo]]:
    groups = defaultdict(list)
    for demo in demos:
        groups[demo.task].append(demo)
    tasks = sorted(groups)
    rng.shuffle(tasks)
    held = set(tasks[:max(1, round(fraction * len(tasks)))])
    train = [demo for task in tasks if task not in held for demo in groups[task]]
    validation = [demo for task in tasks if task in held for demo in groups[task]]
    return train, validation


def demo_loss(editor: Editor, demo: Demo) -> torch.Tensor:
    logprobs = token_logprobs(editor, demo.ids)
    weights = torch.tensor(demo.mask[1:], dtype=logprobs.dtype, device=logprobs.device)
    return -(logprobs * weights).sum() / weights.sum()


@torch.no_grad()
def validation_loss(editor: Editor, demos: list[Demo]) -> float:
    total = sum(float(demo_loss(editor, demo)) * demo.trained_tokens for demo in tqdm(demos, desc="validation", leave=False))
    return total / sum(demo.trained_tokens for demo in demos)


def schedule(steps: int, warmup_fraction: float):
    warmup = max(1, math.ceil(warmup_fraction * steps))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (steps - step) / max(1, steps - warmup))
    return factor


def train_sft(editor: Editor, train: list[Demo], settings: SftSettings, rng: Random, resume: dict | None = None,
              save: Callable[[dict], None] | None = None, every: int = 0) -> list[dict]:
    parameters = trainable_parameters(editor)
    optimizer = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=0.0)
    order = [demo for _ in range(settings.epochs) for demo in rng.sample(train, len(train))]
    steps = math.ceil(len(order) / settings.accumulation)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(steps, settings.warmup_fraction))
    history = []
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        history = resume["history"]

    def state() -> dict:
        return {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "history": history}

    done = min(len(history) * settings.accumulation, len(order))
    window, tokens, start = [], 0, time.perf_counter()
    try:
        with tqdm(order[done:], desc="sft", initial=done, total=len(order)) as bar:
            for index, demo in enumerate(bar, start=done + 1):
                loss = demo_loss(editor, demo)
                (loss / settings.accumulation).backward()
                window.append(loss.item())
                tokens += len(demo.ids)
                if index % settings.accumulation == 0 or index == len(order):
                    norm = float(torch.nn.utils.clip_grad_norm_(parameters, settings.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    history.append({"step": len(history) + 1, "loss": sum(window) / len(window), "grad_norm": norm,
                                    "learning_rate": scheduler.get_last_lr()[0]})
                    window = []
                    bar.set_postfix(loss=f"{history[-1]['loss']:.4f}", lr=f"{history[-1]['learning_rate']:.2e}",
                                    grad=f"{norm:.2f}", tok_s=f"{tokens / (time.perf_counter() - start):.0f}")
                    if save and every and len(history) % every == 0:
                        save(state())
    except KeyboardInterrupt:
        if save:
            save(state())
        raise
    if save:
        save(state())
    return history
