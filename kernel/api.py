API_NAMES = (
    "inspect_model",
    "read_weights",
    "get_activations",
    "token_ids",
    "run_target",
    "evaluate_support",
    "apply_edit",
    "reset_target",
    "final_edit",
)


class KernelError(RuntimeError):
    pass


def as_rows(rows):
    if isinstance(rows, slice):
        return {"slice": [rows.start, rows.stop, rows.step]}
    return rows


def build_api(call) -> dict:
    def inspect_model(full=False):
        return call("inspect_model", full=full)

    def read_weights(name, rows=None):
        return call("read_weights", name=name, rows=as_rows(rows))

    def get_activations(prompts, layer, site="output"):
        return call("get_activations", prompts=prompts, layer=layer, site=site)

    def token_ids(text):
        return call("token_ids", text=text)

    def run_target(prompts):
        return call("run_target", prompts=prompts)

    def evaluate_support():
        return call("evaluate_support")

    def apply_edit(name, u, v):
        return call("apply_edit", name=name, u=u, v=v)

    def reset_target():
        return call("reset_target")

    def final_edit():
        return call("final_edit")

    functions = dict(locals())
    return {name: functions[name] for name in API_NAMES}
