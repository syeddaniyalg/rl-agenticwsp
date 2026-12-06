import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import GenerationConfig

from agent.episode import EpisodeRunner, GroupResult, rollout_settings
from agent.transcript import Trajectory
from common.config import load_config
from editor.logprobs import reference_logprobs, token_logprobs
from editor.model import Editor, load_editor, lora_modules, trainable_parameters
from editor.sampling import left_pad
from kernel.client import start_local_kernel
from models.spec import load_specs
from smoke_kernel import load_task

GB = 1024 ** 3
FORBIDDEN_LORA = ("lm_head", "mtp", "visual", "embed")
PADDING_STEPS = 16
PADDING_TOLERANCE = 0.02
PADDING_NOISE_FACTOR = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load the editor, run one group of episodes, and optionally one backward pass.")
    parser.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/tasks/clinc150_meta_test.jsonl"))
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--kernel-dtype", default=None)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke/episode.json"))
    return parser.parse_args()


def memory(label: str) -> None:
    free, total = torch.cuda.mem_get_info()
    print(f"[{label}] card used {(total - free) / GB:.2f} of {total / GB:.2f} GB, "
          f"editor allocated {torch.cuda.memory_allocated() / GB:.2f} GB, peak {torch.cuda.max_memory_allocated() / GB:.2f} GB", flush=True)


def check_lora(editor: Editor) -> bool:
    modules = lora_modules(editor)
    count = sum(parameter.numel() for parameter in trainable_parameters(editor))
    forbidden = [name for name in modules if any(part in name for part in FORBIDDEN_LORA)]
    kinds = sorted({name.rsplit(".", 1)[-1] for name in modules})
    print(f"LoRA: {len(modules)} modules, {count / 1e6:.1f}M trainable parameters, kinds {kinds}")
    if forbidden:
        print(f"LoRA on modules that should not be trained: {forbidden[:5]}")
    return not forbidden


def greedy(editor: Editor, contexts: list[list[int]], row: int) -> tuple[list[int], list[torch.Tensor]]:
    config = GenerationConfig(do_sample=False, max_new_tokens=PADDING_STEPS, min_new_tokens=PADDING_STEPS, output_logits=True,
                              return_dict_in_generate=True, eos_token_id=[editor.stop_id], pad_token_id=editor.pad_id)
    ids, mask = left_pad(contexts, editor.pad_id, editor.device)
    with torch.no_grad():
        output = editor.model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    return output.sequences[row, ids.shape[1]:].tolist(), [step[row].float().softmax(-1) for step in output.logits]


def compare(alone: tuple, other: tuple) -> tuple[int, float]:
    split = next((step for step, (a, b) in enumerate(zip(alone[0], other[0])) if a != b), PADDING_STEPS)
    distances = [0.5 * (a - b).abs().sum().item() for a, b in zip(alone[1][:split + 1], other[1][:split + 1])]
    return split, max(distances)


def check_padding(editor: Editor, long_ids: list[int]) -> bool:
    editor.model.eval()
    short_ids = long_ids[: len(long_ids) // 3]
    alone = greedy(editor, [short_ids], 0)
    noise_split, noise = compare(alone, greedy(editor, [short_ids, short_ids], 1))
    padded_split, padded = compare(alone, greedy(editor, [long_ids, short_ids], 1))
    print(f"left padding: {len(short_ids)} tokens padded to {len(long_ids)}, {PADDING_STEPS} greedy steps")
    print(f"  batch of two without padding: same tokens for {noise_split} steps, largest total variation {noise:.4f}")
    print(f"  batch of two with padding:    same tokens for {padded_split} steps, largest total variation {padded:.4f}")
    return padded_split == PADDING_STEPS and padded <= PADDING_NOISE_FACTOR * noise + PADDING_TOLERANCE


def print_trajectory(trajectory: Trajectory) -> None:
    print(f"\n===== session {trajectory.session}: {trajectory.summary()}")
    for index, turn in enumerate(trajectory.turns, start=1):
        print(f"--- turn {index} reply\n{turn.reply.strip()}")
        if turn.observation is not None:
            print(f"--- turn {index} observation (ok={turn.ok}, {turn.seconds:.1f} s)\n{turn.observation.strip()}")


def print_scores(result: GroupResult) -> None:
    base = result.scores["base"]
    print(f"\nbase held-out loss {base['loss']:.4f}, accuracy {base['accuracy']:.2f}")
    for session, score in result.scores["sessions"].items():
        keys = ("valid", "failure", "reward", "accuracy", "support_accuracy", "steps", "errors")
        print(f"  session {session}: " + ", ".join(f"{key}={score.get(key)}" for key in keys))
    print(f"group of {len(result.trajectories)} episodes: {result.seconds:.0f} s")


def check_backward(editor: Editor, trajectory: Trajectory) -> None:
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    mask = torch.tensor(trajectory.mask[1:], dtype=torch.float32, device=editor.device)
    policy = token_logprobs(editor, trajectory.ids)
    reference = reference_logprobs(editor, trajectory.ids)
    loss = -(policy * mask).sum() / mask.sum()
    loss.backward()
    torch.cuda.synchronize()
    gap = ((policy.detach() - reference).abs() * mask).max().item()
    grads = sum(parameter.grad.norm().item() ** 2 for parameter in trainable_parameters(editor) if parameter.grad is not None) ** 0.5
    print(f"backward on {len(trajectory.ids)} tokens ({int(mask.sum())} sampled): {time.perf_counter() - start:.1f} s, "
          f"loss {loss.item():.4f}, gradient norm {grads:.4f}, largest policy-reference gap {gap:.4f}")
    memory("after backward")
    editor.model.zero_grad(set_to_none=True)


def save(result: GroupResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"task": result.task_id, "seconds": result.seconds, "scores": result.scores,
            "trajectories": [{**trajectory.summary(), "turns": [asdict(turn) for turn in trajectory.turns]} for trajectory in result.trajectories]}
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print(f"transcripts saved to {path}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    config = load_config(args.config)
    models = load_config(Path(config["models_config"]))
    spec = load_specs(models)[config["editor"]]
    task = load_task(args.tasks)
    client = start_local_kernel(Path(config["kernel_config"]), ["--dtype", args.kernel_dtype] if args.kernel_dtype else [])
    try:
        start = time.perf_counter()
        editor = load_editor(spec.local_dir(Path(models["root"])), spec.settings, config["device"])
        print(f"editor loaded in {time.perf_counter() - start:.0f} s")
        memory("editor loaded")
        runner = EpisodeRunner(editor, client, rollout_settings(config))
        prompt = runner.prompt(task, [example.code for example in task.few_shot])
        checks = [("LoRA targets", check_lora(editor)), ("left padding", check_padding(editor, prompt))]
        result = runner.run_group(task, args.sessions)
        memory("after the group")
        save(result, args.output)
        for trajectory in result.trajectories:
            print_trajectory(trajectory)
        print_scores(result)
        if args.backward:
            check_backward(editor, max(result.trajectories, key=lambda trajectory: len(trajectory.ids)))
        print("\nchecks:\n" + "\n".join(f"  {'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks))
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
