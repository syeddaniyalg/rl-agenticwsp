from dataclasses import dataclass
from random import Random

from agent.prompt import TOOL_NAME
from data.task import Task

SETUP = """examples = {examples}
codes = {codes}
info = inspect_model(full=True)
head = next(name for name in info["parameters"] if "embed_tokens" in name) if info["tied_embeddings"] else "lm_head.weight"
first = {{code: token_ids(code)[0] for code in codes}}
print("output embedding:", head)
print("first answer token of each code:", first)
print("support before editing:", evaluate_support())"""

DIRECTIONS = """layer = {layer}
name = f"model.layers.{{layer}}.mlp.down_proj.weight"
texts = [text for text, _ in examples]
embeddings = read_weights(head, rows=[first[code] for code in codes])
u_rows = embeddings - embeddings.mean(0)
u_rows = u_rows / u_rows.norm(dim=1, keepdim=True)
inputs = get_activations(texts, layer, site="mlp_input")
means = torch.stack([inputs[[i for i, (_, c) in enumerate(examples) if c == code]].mean(0) for code in codes])
center = means.mean(0)
offsets = means - center
basis = center / center.norm()
directions = offsets - (offsets @ basis)[:, None] * basis
v_rows = directions / (directions * offsets).sum(1, keepdim=True)
size = get_activations(texts, layer).norm(dim=1).mean().item()
print("u shape:", list(u_rows.T.shape), "v shape:", list(v_rows.T.shape))
print("mean norm of the layer output:", round(size, 3))"""

SEARCH = """results = {{}}
for factor in {factors}:
    reset_target()
    apply_edit(name, u_rows.T * (factor * size), v_rows.T)
    results[factor] = evaluate_support()
    print(factor, results[factor])
best = min(results, key=lambda factor: results[factor]["loss"])
reset_target()
apply_edit(name, u_rows.T * (best * size), v_rows.T)
print("chosen factor:", best, evaluate_support())"""

FINISH = "final_edit()"

SCALES = {
    "layer_output": "size = get_activations(texts, layer).norm(dim=1).mean().item()",
    "down_proj_output": "size = (inputs @ read_weights(name).T).norm(dim=1).mean().item()",
}

OPENERS = {
    "setup": [
        "I will first record the examples, find the output embedding, and check the current support accuracy.",
        "First I set up the examples and look at the answer tokens and the current accuracy.",
        "Let me start by storing the examples and checking how the target model does now.",
    ],
    "directions": [
        "Next I build a low-rank edit for layer {layer}: u points from the mean code embedding toward each correct code, and v responds to the activation pattern of each class.",
        "I will build one rank-{k} edit on layer {layer}, mapping the class-specific part of the MLP input to the answer token of that class.",
        "Now I compute the edit directions at layer {layer} from the class means of the down-projection input and the code embeddings.",
    ],
    "search": [
        "I will try a few scales, keep the one with the lowest support loss, and apply it.",
        "Now I search over the edit scale and apply the best one on the support examples.",
        "Let me test several scales of this edit and keep the best one.",
    ],
    "finish": [
        "The edit with the lowest support loss is applied, so I end the episode.",
        "The chosen edit is in place. I finish the episode.",
        "This edit is applied, so I call final_edit().",
    ],
}


@dataclass(frozen=True)
class Variant:
    layer: int
    factors: tuple[float, ...]
    scale: str = "layer_output"


def tool_reply(sentence: str, code: str) -> str:
    return f"{sentence}\n\n<tool_call>\n<function={TOOL_NAME}>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"


def scripted_replies(task: Task, variant: Variant, rng: Random) -> list[str]:
    examples = [(example.text, example.code) for example in task.few_shot]
    codes = sorted(task.codes.values())
    cells = [
        ("setup", SETUP.format(examples=repr(examples), codes=repr(codes))),
        ("directions", DIRECTIONS.format(layer=variant.layer).replace(SCALES["layer_output"], SCALES[variant.scale])),
        ("search", SEARCH.format(factors=repr(list(variant.factors)))),
        ("finish", FINISH),
    ]
    return [tool_reply(rng.choice(OPENERS[step]).format(layer=variant.layer, k=len(codes)), code) for step, code in cells]
