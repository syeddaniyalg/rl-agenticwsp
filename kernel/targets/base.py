import torch
from torch import nn


class TargetAdapter:
    model_types: tuple[str, ...] = ()
    editable_suffix = "mlp.down_proj"

    def layers(self, model) -> nn.ModuleList:
        return model.model.layers

    def editable_modules(self, model) -> dict[str, nn.Linear]:
        return {f"{name}.weight": module for name, module in model.named_modules() if name.endswith(self.editable_suffix)}

    def hidden_states(self, model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    def logits(self, model, hidden: torch.Tensor) -> torch.Tensor:
        return model.lm_head(hidden)

    def tied_embeddings(self, model) -> bool:
        return model.get_output_embeddings().weight is model.get_input_embeddings().weight

    def describe(self, model) -> dict:
        config = model.config.get_text_config()
        info = {
            "type": config.model_type,
            "n_layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "vocab_size": config.vocab_size,
        }
        layer_types = getattr(config, "layer_types", None)
        if layer_types:
            info["layer_types"] = list(layer_types)
        return info
