from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
STOP_TOKEN = "<|im_end|>"
POLICY = "default"
REFERENCE = "reference"


class CpuEmbedding(nn.Module):
    def __init__(self, embedding: nn.Embedding, device: torch.device):
        super().__init__()
        self.weight = embedding.weight.detach().to("cpu")
        self.padding_idx = embedding.padding_idx
        self.output_device = device

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.to("cpu"), self.weight, self.padding_idx).to(self.output_device)


@dataclass
class Editor:
    model: PeftModel
    tokenizer: object
    device: torch.device
    stop_id: int
    pad_id: int

    @property
    def inner(self):
        return self.model.get_base_model()


def quantization_config(settings: dict) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=settings["quantization"],
        bnb_4bit_use_double_quant=settings["double_quant"],
        bnb_4bit_compute_dtype=DTYPES[settings["compute_dtype"]],
    )


def lora_config(settings: dict) -> LoraConfig:
    return LoraConfig(
        r=settings["lora_rank"],
        lora_alpha=settings["lora_alpha"],
        lora_dropout=settings["lora_dropout"],
        target_modules=settings["lora_targets"],
        task_type="CAUSAL_LM",
    )


def load_base(path: Path, settings: dict, device: torch.device):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        quantization_config=quantization_config(settings),
        dtype=DTYPES[settings["compute_dtype"]],
        device_map={"": device},
    )
    if settings["gradient_checkpointing"]:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    return model


def attach_lora(base, settings: dict, adapter: Path | None) -> PeftModel:
    if adapter is None:
        return get_peft_model(base, lora_config(settings))
    return PeftModel.from_pretrained(base, adapter, is_trainable=True)


def load_editor(path: Path, settings: dict, device: str, adapter: Path | None = None) -> Editor:
    device = torch.device(device)
    model = attach_lora(load_base(path, settings, device), settings, adapter)
    if settings["offload_embedding"]:
        inner = model.get_base_model()
        inner.set_input_embeddings(CpuEmbedding(inner.get_input_embeddings(), device))
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(path)
    return Editor(model, tokenizer, device, tokenizer.convert_tokens_to_ids(STOP_TOKEN), tokenizer.pad_token_id)


def load_reference(editor: Editor, adapter: Path) -> None:
    editor.model.load_adapter(adapter, adapter_name=REFERENCE, is_trainable=False)


def save_adapter(editor: Editor, path: Path) -> None:
    editor.model.save_pretrained(path, selected_adapters=[POLICY])


def lora_modules(editor: Editor) -> list[str]:
    return sorted({name.rsplit(".lora_A", 1)[0] for name, _ in editor.model.named_parameters() if ".lora_A" in name})


def trainable_parameters(editor: Editor) -> list[torch.nn.Parameter]:
    return [parameter for parameter in editor.model.parameters() if parameter.requires_grad]
