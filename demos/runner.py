import time
from pathlib import Path

from transformers import AutoTokenizer

from agent.episode import EpisodeRunner, GroupResult, RolloutSettings
from agent.transcript import new_trajectory
from data.task import Task
from editor.model import STOP_TOKEN, Editor
from kernel.client import KernelClient


def tokenizer_editor(path: Path) -> Editor:
    tokenizer = AutoTokenizer.from_pretrained(path)
    return Editor(None, tokenizer, None, tokenizer.convert_tokens_to_ids(STOP_TOKEN), tokenizer.pad_token_id)


class ScriptedRunner(EpisodeRunner):
    def __init__(self, editor: Editor, client: KernelClient, settings: RolloutSettings):
        super().__init__(editor, client, settings)
        self.scripts: dict[int, list[list[int]]] = {}

    def run_scripted(self, task: Task, replies: list[list[str]]) -> GroupResult:
        start = time.perf_counter()
        episode = self.client.start_episode(task, len(replies))
        try:
            prompt = self.prompt(task, episode["base_outputs"])
            trajectories = [new_trajectory(session, prompt) for session in episode["sessions"]]
            self.scripts = {session: [self.reply_ids(text) for text in texts] for session, texts in zip(episode["sessions"], replies)}
            self.play(trajectories)
            scores = self.client.score(task)
        finally:
            self.client.end_episode()
        return GroupResult(task.id, trajectories, scores, time.perf_counter() - start)

    def reply_ids(self, text: str) -> list[int]:
        return self.encoder.encode(text) + [self.editor.stop_id]

    def play(self, trajectories) -> None:
        for turn in range(self.settings.max_steps):
            active = [trajectory for trajectory in trajectories if not trajectory.done]
            if not active:
                break
            for trajectory in active:
                script = self.scripts[trajectory.session]
                if turn < len(script):
                    self.advance(trajectory, script[turn])
                else:
                    trajectory.end = "script_end"
