from kernel.targets.base import TargetAdapter
from kernel.targets.gemma3 import Gemma3Adapter
from kernel.targets.qwen3_5 import Qwen35Adapter

ADAPTERS: dict[str, type[TargetAdapter]] = {
    model_type: adapter for adapter in (Qwen35Adapter, Gemma3Adapter) for model_type in adapter.model_types
}


def get_adapter(model) -> TargetAdapter:
    model_type = model.config.model_type
    if model_type not in ADAPTERS:
        raise KeyError(f"No target adapter for model type '{model_type}'. Known types: {sorted(ADAPTERS)}")
    return ADAPTERS[model_type]()
