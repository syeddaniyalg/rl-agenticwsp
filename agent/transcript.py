from dataclasses import dataclass, field

OBSERVATION_OPEN = "\n<|im_start|>user\n<tool_response>\n"
OBSERVATION_CLOSE = "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
STOP_TEXT = "<|im_end|>"


@dataclass
class Turn:
    reply: str
    code: str | None
    observation: str | None
    ok: bool | None
    seconds: float


@dataclass
class Trajectory:
    session: int
    ids: list[int]
    mask: list[int]
    prompt_length: int
    turns: list[Turn] = field(default_factory=list)
    steps: int = 0
    end: str | None = None

    @property
    def done(self) -> bool:
        return self.end is not None

    @property
    def sampled_tokens(self) -> int:
        return sum(self.mask)

    def extend(self, ids: list[int], sampled: bool) -> None:
        self.ids.extend(ids)
        self.mask.extend([int(sampled)] * len(ids))

    def summary(self) -> dict:
        return {"session": self.session, "steps": self.steps, "end": self.end, "tokens": len(self.ids),
                "sampled_tokens": self.sampled_tokens, "errors": sum(turn.ok is False for turn in self.turns)}


def new_trajectory(session: int, prompt: list[int]) -> Trajectory:
    return Trajectory(session, list(prompt), [0] * len(prompt), len(prompt))


class TranscriptEncoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.open_ids = self.encode(OBSERVATION_OPEN)
        self.close_ids = self.encode(OBSERVATION_CLOSE)
        self.stop_ids = self.encode(STOP_TEXT)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def observation_ids(self, observation: str) -> list[int]:
        body = self.tokenizer.encode(observation.strip(), add_special_tokens=False, split_special_tokens=True)
        return self.open_ids + body + self.close_ids

    def reply_text(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False).removesuffix(STOP_TEXT)
