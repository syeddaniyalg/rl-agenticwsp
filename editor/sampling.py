import torch
from transformers import GenerationConfig

from editor.model import Editor


def sampling_config(editor: Editor, max_new_tokens: int, temperature: float) -> GenerationConfig:
    return GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        min_p=None,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        eos_token_id=[editor.stop_id],
        pad_token_id=editor.pad_id,
    )


def left_pad(sequences: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(sequence) for sequence in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        ids[row, width - len(sequence):] = torch.tensor(sequence, dtype=torch.long)
        mask[row, width - len(sequence):] = 1
    return ids.to(device), mask.to(device)


def micro_batches(lengths: list[int], max_batch_tokens: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    batches, current = [], []
    for index in order:
        if current and (len(current) + 1) * lengths[index] > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(index)
    return batches + [current] if current else batches


def cut_at_stop(tokens: list[int], stop_id: int) -> list[int]:
    if stop_id in tokens:
        return tokens[:tokens.index(stop_id) + 1]
    return tokens


@torch.no_grad()
def generate_batch(editor: Editor, contexts: list[list[int]], config: GenerationConfig) -> list[list[int]]:
    ids, mask = left_pad(contexts, editor.pad_id, editor.device)
    output = editor.model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    return [cut_at_stop(row.tolist(), editor.stop_id) for row in output[:, ids.shape[1]:]]


def sample(editor: Editor, contexts: list[list[int]], max_new_tokens: int, temperature: float, max_batch_tokens: int) -> list[list[int]]:
    editor.model.eval()
    config = sampling_config(editor, max_new_tokens, temperature)
    replies: list[list[int]] = [[] for _ in contexts]
    for batch in micro_batches([len(context) + max_new_tokens for context in contexts], max_batch_tokens):
        for index, reply in zip(batch, generate_batch(editor, [contexts[index] for index in batch], config)):
            replies[index] = reply
    return replies
