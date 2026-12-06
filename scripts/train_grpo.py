import argparse
import json
import os
import shutil
import statistics
import sys
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from tqdm import tqdm

from agent.episode import EpisodeRunner, GroupResult, rollout_settings
from common.config import load_config
from common.seed import SEED
from data.loading import load_builder
from data.tasks import task_stream
from editor.model import Editor, load_editor, load_reference, save_adapter, trainable_parameters
from kernel.client import start_local_kernel
from models.spec import load_specs
from training.grpo import GrpoSettings, advantages, group_rewards, trajectory_loss

SCORE_KEYS = ("valid", "failure", "reward", "accuracy", "support_accuracy", "edit")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the editor with GRPO, starting from the warm-up adapter.")
    parser.add_argument("--config", type=Path, default=Path("configs/grpo.yaml"))
    parser.add_argument("--kernel-dtype", default=None)
    return parser.parse_args()


def grpo_settings(config: dict) -> GrpoSettings:
    return GrpoSettings(**{key: config[key] for key in GrpoSettings.__dataclass_fields__})


def meta_train_tasks(config: dict, start: int, count: int) -> list:
    tasks_config = load_config(Path(config["tasks_config"]))
    entry = tasks_config["meta_train"]
    builder = load_builder(tasks_config, entry["source"], entry["split"], entry["k_set"])
    return list(islice(task_stream(builder, entry["name"]), start, start + count))


def episode_record(step: int, result: GroupResult, rewards: list[float]) -> dict:
    sessions = []
    for trajectory, reward in zip(result.trajectories, rewards):
        score = result.scores["sessions"][trajectory.session]
        sessions.append({**trajectory.summary(), **{key: score.get(key) for key in SCORE_KEYS}, "clipped_reward": reward,
                         "turns": [asdict(turn) for turn in trajectory.turns]})
    return {"step": step, "task": result.task_id, "seconds": result.seconds, "base": result.scores["base"], "sessions": sessions}


def append_json(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, default=str) + "\n")


def learn_from_group(editor: Editor, result: GroupResult, rewards: list[float], settings: GrpoSettings) -> dict | None:
    group_advantages = advantages(rewards, settings.epsilon)
    if group_advantages is None:
        return None
    losses, kls = [], []
    for trajectory, advantage in zip(result.trajectories, group_advantages):
        loss, info = trajectory_loss(editor, trajectory, advantage, settings)
        (loss / (settings.group_size * settings.tasks_per_step)).backward()
        losses.append(loss.item())
        kls.append(info["kl"])
    return {"loss": statistics.mean(losses), "kl": statistics.mean(kls)}


def train_step(step: int, editor: Editor, runner: EpisodeRunner, optimizer, tasks: list, settings: GrpoSettings, episodes: Path) -> dict:
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    rewards, gains, valid, learned = [], [], [], []
    for task in tasks:
        result = runner.run_group(task, settings.group_size)
        torch.cuda.empty_cache()
        group = group_rewards(result, settings.reward_clip)
        append_json(episodes, episode_record(step, result, group))
        scores = [result.scores["sessions"][trajectory.session] for trajectory in result.trajectories]
        rewards += group
        valid += [score["valid"] for score in scores]
        gains += [score["accuracy"] - result.scores["base"]["accuracy"] for score in scores if score["valid"]]
        outcome = learn_from_group(editor, result, group, settings)
        if outcome is not None:
            learned.append(outcome)
        torch.cuda.empty_cache()
    grad_norm = None
    if learned:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_parameters(editor), settings.max_grad_norm))
        optimizer.step()
    return {
        "step": step + 1,
        "reward": statistics.mean(rewards),
        "valid_rate": sum(valid) / len(valid),
        "accuracy_change": statistics.mean(gains) if gains else None,
        "skipped_groups": len(tasks) - len(learned),
        "loss": statistics.mean(item["loss"] for item in learned) if learned else None,
        "kl": statistics.mean(item["kl"] for item in learned) if learned else None,
        "grad_norm": grad_norm,
        "seconds": time.perf_counter() - start,
    }


def save_checkpoint(editor: Editor, optimizer, step: int, last: Path) -> None:
    staging = last.with_name(last.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    save_adapter(editor, staging / "adapter")
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()}, staging / "state.pt")
    shutil.rmtree(last, ignore_errors=True)
    staging.rename(last)


def restore(optimizer, last: Path) -> int:
    state = torch.load(last / "state.pt", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]


def postfix(metrics: dict) -> dict:
    shown = {"reward": metrics["reward"], "valid": metrics["valid_rate"], "d_acc": metrics["accuracy_change"], "kl": metrics["kl"]}
    return {key: "n/a" if value is None else f"{value:.3f}" for key, value in shown.items()} | {"step_s": f"{metrics['seconds']:.0f}"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    config = load_config(args.config)
    settings = grpo_settings(config)
    run_dir = Path(config["run_dir"])
    last = run_dir / "checkpoints" / "last"
    resume = (last / "state.pt").exists()
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, run_dir / "config.yaml")
    torch.manual_seed(SEED)
    agent = load_config(Path(config["agent_config"]))
    models = load_config(Path(agent["models_config"]))
    spec = load_specs(models)[agent["editor"]]
    client = start_local_kernel(Path(agent["kernel_config"]), ["--dtype", args.kernel_dtype] if args.kernel_dtype else [])
    try:
        adapter = last / "adapter" if resume else Path(config["reference_adapter"])
        editor = load_editor(spec.local_dir(Path(models["root"])), spec.settings, agent["device"], adapter)
        load_reference(editor, Path(config["reference_adapter"]))
        optimizer = torch.optim.AdamW(trainable_parameters(editor), lr=settings.learning_rate, weight_decay=0.0)
        first = restore(optimizer, last) if resume else 0
        print(f"{'resuming from' if resume else 'starting at'} step {first}")
        runner = EpisodeRunner(editor, client, rollout_settings(agent))
        per_step = settings.tasks_per_step
        tasks = meta_train_tasks(config, first * per_step, (config["steps"] - first) * per_step)
        with tqdm(range(first, config["steps"]), desc="grpo steps", initial=first, total=config["steps"]) as bar:
            for step in bar:
                batch = tasks[(step - first) * per_step:(step - first + 1) * per_step]
                metrics = train_step(step, editor, runner, optimizer, batch, settings, run_dir / "logs" / "episodes.jsonl")
                append_json(run_dir / "logs" / "train.jsonl", metrics)
                bar.set_postfix(postfix(metrics))
                if (step + 1) % config["checkpoint_every"] == 0 or step + 1 == config["steps"]:
                    save_checkpoint(editor, optimizer, step + 1, last)
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
