from kernel.targets.base import TargetAdapter


class Qwen35Adapter(TargetAdapter):
    model_types = ("qwen3_5", "qwen3_5_text")
