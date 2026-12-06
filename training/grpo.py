import math
from dataclasses import dataclass

import torch

from agent.episode import GroupResult
from agent.transcript import Trajectory
from editor.logprobs import reference_logprobs, token_logprobs
from editor.model import REFERENCE, Editor


@dataclass(frozen=True)
class GrpoSettings:
    group_size: int
    tasks_per_step: int
    learning_rate: float
    max_grad_norm: float
    beta: float
    clip: float
    epsilon: float
    reward_clip: float


def group_rewards(result: GroupResult, reward_clip: float) -> list[float]:
    sessions = result.scores["sessions"]
    rewards = []
    for trajectory in result.trajectories:
        score = sessions[trajectory.session]
        valid = score["valid"] and math.isfinite(score["reward"])
        rewards.append(max(-reward_clip, min(reward_clip, score["reward"])) if valid else -reward_clip)
    return rewards


def advantages(rewards: list[float], epsilon: float) -> list[float] | None:
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
    if std == 0:
        return None
    return [(reward - mean) / (std + epsilon) for reward in rewards]


def trajectory_loss(editor: Editor, trajectory: Trajectory, advantage: float, settings: GrpoSettings) -> tuple[torch.Tensor, dict]:
    reference = reference_logprobs(editor, trajectory.ids, REFERENCE)
    current = token_logprobs(editor, trajectory.ids)
    weights = torch.tensor(trajectory.mask[1:], dtype=current.dtype, device=current.device)
    ratio = torch.exp(current - current.detach())
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - settings.clip, 1 + settings.clip) * advantage)
    log_ratio = reference.to(current.device) - current
    kl = torch.exp(log_ratio) - log_ratio - 1
    loss = -((surrogate - settings.beta * kl) * weights).sum() / weights.sum()
    return loss, {"kl": float((kl.detach() * weights).sum() / weights.sum())}
