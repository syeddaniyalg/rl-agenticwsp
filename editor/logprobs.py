import contextlib

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from editor.model import POLICY, Editor

CHUNK = 512


def chunk_logprobs(hidden: torch.Tensor, head: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, head).float()
    picked = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)


def head_logprobs(hidden: torch.Tensor, head: torch.Tensor, targets: torch.Tensor, chunk: int) -> torch.Tensor:
    parts = []
    for start in range(0, targets.shape[1], chunk):
        arguments = (hidden[:, start:start + chunk], head, targets[:, start:start + chunk])
        if torch.is_grad_enabled():
            parts.append(checkpoint(chunk_logprobs, *arguments, use_reentrant=False))
        else:
            parts.append(chunk_logprobs(*arguments))
    return torch.cat(parts, dim=1)


def activation_storage(offload: bool):
    if offload and torch.is_grad_enabled():
        return torch.autograd.graph.save_on_cpu(pin_memory=True)
    return contextlib.nullcontext()


def token_logprobs(editor: Editor, ids: list[int], offload: bool = True, chunk: int = CHUNK) -> torch.Tensor:
    editor.model.train()
    inner = editor.inner
    tokens = torch.tensor([ids], dtype=torch.long)
    embeds = inner.get_input_embeddings()(tokens).to(editor.device)
    with activation_storage(offload):
        hidden = inner.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
    targets = tokens[:, 1:].to(editor.device)
    return head_logprobs(hidden[:, :-1], inner.get_output_embeddings().weight, targets, chunk)[0]


@torch.no_grad()
def reference_logprobs(editor: Editor, ids: list[int], adapter: str | None = None, chunk: int = CHUNK) -> torch.Tensor:
    if adapter is None:
        with editor.model.disable_adapter():
            return token_logprobs(editor, ids, offload=False, chunk=chunk)
    editor.model.set_adapter(adapter, inference_mode=True)
    try:
        return token_logprobs(editor, ids, offload=False, chunk=chunk)
    finally:
        editor.model.set_adapter(POLICY)
