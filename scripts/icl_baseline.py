import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from tqdm import tqdm

from common.config import load_config
from data.task import read_tasks
from kernel.prompting import INSTRUCTION
from kernel.server import load_target
from kernel.target import chunks
from training.reference_lora import examples_of, task_codes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="In-context learning baseline: the few-shot examples go into the target's prompt and no weight is changed.")
    parser.add_argument("--kernel-config", type=Path, default=Path("configs/kernel.yaml"))
    parser.add_argument("--tasks-config", type=Path, default=Path("configs/tasks.yaml"))
    parser.add_argument("--task-set", default="clinc150_meta_test")
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation/icl.jsonl"))
    parser.add_argument("--dtype", default=None)
    return parser.parse_args()


def icl_message(codes: list[str], shots: list[dict], text: str) -> str:
    lines = "\n".join(f"Text: {shot['text']}\nCode: {shot['code']}" for shot in shots)
    return f"{INSTRUCTION}\nAllowed codes: {', '.join(codes)}\nExamples:\n{lines}\nNow classify this text.\nText: {text}"


def prompt_ids(target, message: str) -> list[int]:
    prompt = target.tokenizer.apply_chat_template([{"role": "user", "content": message}], add_generation_prompt=True,
                                                  enable_thinking=False, tokenize=False)
    return target.tokenizer.encode(prompt, add_special_tokens=False)


def icl_scores(target, codes: list[str], shots: list[dict], examples: list[dict]) -> dict:
    prompts = [prompt_ids(target, icl_message(codes, shots, example["text"])) for example in examples]
    answers = [target.prompts.answer_ids(example["code"]) for example in examples]
    losses = [loss for prompt_chunk, answer_chunk in zip(chunks(prompts, target.batch_size), chunks(answers, target.batch_size))
              for loss in target.answer_losses(prompt_chunk, answer_chunk)]
    outputs = [output for chunk in chunks(prompts, target.batch_size) for output in target.greedy(chunk)]
    correct = [output == example["code"] for output, example in zip(outputs, examples)]
    return {"loss": statistics.mean(losses), "accuracy": sum(correct) / len(correct)}


def task_record(target, task) -> dict:
    start = time.perf_counter()
    codes, shots, held_out = task_codes(task), examples_of(task.few_shot), examples_of(task.held_out)
    base = target.evaluate(codes, held_out, None)
    icl = icl_scores(target, codes, shots, held_out)
    session = {"session": 0, "steps": 0, "errors": 0, "valid": True, "failure": None, "reward": base["loss"] - icl["loss"],
               "loss": icl["loss"], "accuracy": icl["accuracy"], "edit": {"matrices": 0, "relative_norm": 0.0}}
    return {"task": task.id, "k": task.k, "seconds": time.perf_counter() - start,
            "base": {"loss": base["loss"], "accuracy": base["accuracy"]}, "sessions": [session]}


def read_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    target = load_target(load_config(args.kernel_config), dtype=args.dtype)
    tasks = read_tasks(Path(load_config(args.tasks_config)["output_root"]) / f"{args.task_set}.jsonl")[:args.tasks]
    records = read_done(args.output)
    done = {record["task"] for record in records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tqdm([task for task in tasks if task.id not in done], desc=f"icl {args.task_set}") as bar:
        for task in bar:
            record = task_record(target, task)
            with args.output.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            records.append(record)
            changes = [r["sessions"][0]["accuracy"] - r["base"]["accuracy"] for r in records]
            bar.set_postfix(d_acc=f"{statistics.mean(changes):+.3f}", task_s=f"{record['seconds']:.0f}")


if __name__ == "__main__":
    main()
