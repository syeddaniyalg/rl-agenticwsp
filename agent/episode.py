import time
from dataclasses import dataclass

from tqdm import tqdm

from agent.parser import parse_reply
from agent.prompt import PromptSettings, messages, prompt_ids
from agent.transcript import Trajectory, TranscriptEncoder, Turn, new_trajectory
from data.task import Task
from editor.model import Editor
from editor.sampling import sample
from kernel.client import KernelClient


@dataclass(frozen=True)
class RolloutSettings:
    max_steps: int
    token_cap: int
    turn_tokens: int
    min_turn_tokens: int
    temperature: float
    max_batch_tokens: int


@dataclass
class GroupResult:
    task_id: str
    trajectories: list[Trajectory]
    scores: dict
    seconds: float


class EpisodeRunner:
    def __init__(self, editor: Editor, client: KernelClient, settings: RolloutSettings):
        self.editor = editor
        self.client = client
        self.settings = settings
        self.encoder = TranscriptEncoder(editor.tokenizer)
        self.info = client.info()
        self.prompt_settings = PromptSettings(settings.max_steps, self.info["cell_timeout"], self.info["output_limit"])

    def run_group(self, task: Task, sessions: int) -> GroupResult:
        start = time.perf_counter()
        episode = self.client.start_episode(task, sessions)
        try:
            prompt = self.prompt(task, episode["base_outputs"])
            trajectories = [new_trajectory(session, prompt) for session in episode["sessions"]]
            self.run_turns(trajectories)
            scores = self.client.score(task)
        finally:
            self.client.end_episode()
        return GroupResult(task.id, trajectories, scores, time.perf_counter() - start)

    def prompt(self, task: Task, outputs: list[str]) -> list[int]:
        return prompt_ids(self.editor.tokenizer, messages(self.info, task, outputs, self.prompt_settings))

    def run_turns(self, trajectories: list[Trajectory]) -> None:
        with tqdm(total=len(trajectories), desc="episodes finished", leave=False) as bar:
            for turn in range(1, self.settings.max_steps + 1):
                active = [trajectory for trajectory in trajectories if not trajectory.done]
                if not active:
                    break
                replies = sample(self.editor, [trajectory.ids for trajectory in active], self.settings.turn_tokens,
                                 self.settings.temperature, self.settings.max_batch_tokens)
                for trajectory, reply in zip(active, replies):
                    self.advance(trajectory, reply)
                bar.update(sum(trajectory.done for trajectory in active))
                bar.set_postfix(turn=turn, tokens=max(len(trajectory.ids) for trajectory in trajectories))

    def advance(self, trajectory: Trajectory, reply: list[int]) -> None:
        reply = reply[:self.settings.token_cap - len(trajectory.ids)]
        stopped = bool(reply) and reply[-1] == self.editor.stop_id
        trajectory.extend(reply, sampled=True)
        text = self.encoder.reply_text(reply)
        if not stopped and len(trajectory.ids) >= self.settings.token_cap:
            return self.finish(trajectory, text, "token_cap")
        if not stopped:
            trajectory.extend(self.encoder.stop_ids, sampled=False)
        parsed = parse_reply(text)
        if not parsed.has_call:
            return self.finish(trajectory, text, "no_tool_call")
        trajectory.steps += 1
        start = time.perf_counter()
        output, ok, finished = self.execute(trajectory, parsed)
        trajectory.turns.append(Turn(text, parsed.code, output, ok, time.perf_counter() - start))
        if finished:
            trajectory.end = "final_edit"
        elif trajectory.steps >= self.settings.max_steps:
            trajectory.end = "max_steps"
        else:
            self.observe(trajectory, output)

    def execute(self, trajectory: Trajectory, parsed) -> tuple[str, bool, bool]:
        if parsed.error is not None:
            return parsed.error, False, False
        result = self.client.execute(trajectory.session, parsed.code)
        output = result["output"]
        if parsed.extra_calls:
            output += f"\nOnly the first tool call was run; {parsed.extra_calls} more were ignored."
        return output, result["ok"], result["finished"]

    def observe(self, trajectory: Trajectory, output: str) -> None:
        header = f"[step {trajectory.steps}/{self.settings.max_steps}]"
        observation = self.encoder.observation_ids(f"{header}\n{output}")
        if self.settings.token_cap - len(trajectory.ids) - len(observation) < self.settings.min_turn_tokens:
            trajectory.end = "token_cap"
            return
        trajectory.extend(observation, sampled=False)

    def finish(self, trajectory: Trajectory, text: str, reason: str) -> None:
        trajectory.turns.append(Turn(text, None, None, None, 0.0))
        trajectory.end = reason


def rollout_settings(config: dict) -> RolloutSettings:
    return RolloutSettings(**{key: config[key] for key in RolloutSettings.__dataclass_fields__})
