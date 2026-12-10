import argparse
from pathlib import Path

from tqdm import tqdm

from data.task import Task, TaskExample, read_tasks
from kernel.client import start_local_kernel

DEMO_TEXTS = {
    "weather": ["will it rain tomorrow", "how hot is it outside", "is it going to snow this weekend",
                "what is the forecast for today", "do i need an umbrella", "how windy is it right now"],
    "alarm": ["set an alarm for 7 am", "wake me up at six", "cancel my morning alarm",
              "set an alarm in ten minutes", "change my alarm to 8", "turn off all alarms"],
    "translate": ["how do you say hello in french", "translate thank you to spanish", "what is cat in german",
                  "say good night in italian", "translate where is the station to japanese", "how is goodbye said in portuguese"],
}
DEMO_CODES = {"weather": "KXQ", "alarm": "BDF", "translate": "MZT"}

HAND_EDIT = """examples = EXAMPLES
codes = sorted({code for _, code in examples})
layer = inspect_model()["architecture"]["n_layers"] - 1
name = f"model.layers.{layer}.mlp.down_proj.weight"
texts = [text for text, _ in examples]
inputs = get_activations(texts, layer=layer, site="mlp_input")
outputs = get_activations(texts, layer=layer, site="output")
centre = inputs.mean(dim=0)
embed = read_weights("model.embed_tokens.weight", rows=[token_ids(code)[0] for code in codes])
scale = 0.5 * outputs.norm(dim=1).mean()
u_columns, v_columns = [], []
for row, code in enumerate(codes):
    direction = inputs[[i for i, (_, c) in enumerate(examples) if c == code]].mean(dim=0) - centre
    u_columns.append(scale * embed[row] / embed[row].norm())
    v_columns.append(direction / direction.pow(2).sum())
print(apply_edit(name, torch.stack(u_columns, dim=1), torch.stack(v_columns, dim=1)))
evaluate_support()"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check every kernel function once on the target model.")
    parser.add_argument("--config", type=Path, default=Path("configs/kernel.yaml"))
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/tasks/clinc150_meta_test.jsonl"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    return parser.parse_args()


def demo_task() -> Task:
    few_shot, held_out = [], []
    for label, texts in DEMO_TEXTS.items():
        examples = [TaskExample(f"demo-{label}-{i}", text, label, DEMO_CODES[label]) for i, text in enumerate(texts)]
        few_shot += examples[:2]
        held_out += examples[2:]
    return Task("demo-0", "demo", "demo", dict(DEMO_CODES), few_shot, held_out)


def load_task(path: Path) -> Task:
    if path.exists():
        return read_tasks(path)[0]
    print(f"{path} not found; using a small built-in demo task instead.")
    return demo_task()


def session_zero_cells(task: Task) -> list[tuple[str, str, object]]:
    code = sorted(task.codes.values())[0]
    texts = [example.text for example in task.few_shot[:3]]
    examples = [(example.text, example.code) for example in task.few_shot]
    return [
        ("inspect_model", 'info = inspect_model()\nprint(info["architecture"]["n_layers"], len(info["editable"]), info["tied_embeddings"])', passed),
        ("read_weights", 'read_weights("model.layers.0.mlp.down_proj.weight")', contains("shape=[1024, 3584]")),
        ("token_ids and rows", f'read_weights("model.embed_tokens.weight", rows=token_ids({code!r}))', passed),
        ("get_activations", f"get_activations({texts!r}, layer=5, site='mlp_input')", contains("shape=[3, 3584]")),
        ("run_target", f"run_target({texts!r})", passed),
        ("evaluate_support", "evaluate_support()", passed),
        ("autograd refused", "x = torch.ones(3, requires_grad=True)\n(x * 2).sum().backward()", failed_with("PermissionError")),
        ("invalid edit refused", 'apply_edit("model.layers.0.mlp.down_proj.weight", torch.zeros(5, 2), torch.zeros(3584, 2))', failed_with("EditError")),
        ("edit and reset", 'apply_edit("model.layers.0.mlp.down_proj.weight", torch.randn(1024, 8), torch.randn(3584, 8))\nprint(reset_target())\nevaluate_support()', passed),
        ("hand-written edit", HAND_EDIT.replace("EXAMPLES", repr(examples)), passed),
        ("final_edit", "final_edit()", finished),
    ]


def session_one_cells() -> list[tuple[str, str, object]]:
    return [
        ("timeout", "while True:\n    pass", failed_with("TimeoutError")),
        ("namespace after restart", "print(evaluate_support())", passed),
        ("system commands refused", "import os\nos.system('echo refused')", failed_with("PermissionError")),
        ("file access refused", "open('refused.txt', 'w')", failed_with("NameError")),
        ("hidden attributes refused", "().__class__.__bases__", failed_with("PermissionError")),
    ]


def passed(result: dict) -> bool:
    return result["ok"]


def finished(result: dict) -> bool:
    return result["ok"] and result["finished"]


def contains(text: str):
    return lambda result: result["ok"] and text in result["output"]


def failed_with(text: str):
    return lambda result: not result["ok"] and text in result["output"]


def run_cells(client, session: int, cells: list) -> list[tuple[str, bool]]:
    checks = []
    for name, code, check in tqdm(cells, desc=f"session {session}"):
        result = client.execute(session, code)
        ok = check(result)
        checks.append((name, ok))
        tqdm.write(f"--- {name}: {'PASS' if ok else 'FAIL'} ({result['seconds']:.2f} s)\n{result['output'].rstrip()}")
    return checks


def report(checks: list[tuple[str, bool]], scores: dict, info: dict) -> None:
    print("\nscores:")
    print(f"  base held-out loss {scores['base']['loss']:.4f}, accuracy {scores['base']['accuracy']:.2f}")
    for session, result in scores["sessions"].items():
        print(f"  session {session}: {result}")
    print(f"\npeak memory on {info['device']} ({info['dtype']}): {info['peak_memory_gb']}")
    print("\nchecks:")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} checks passed")


def main() -> None:
    args = parse_args()
    task = load_task(args.tasks)
    extra = ["--cell-timeout", "10"] + (["--device", args.device] if args.device else []) + (["--dtype", args.dtype] if args.dtype else [])
    client = start_local_kernel(args.config, extra)
    try:
        episode = client.start_episode(task, sessions=2)
        print(f"task {task.id}: K={task.k}, base support accuracy {episode['support']['accuracy']:.2f}, base outputs {episode['base_outputs'][:4]}")
        checks = run_cells(client, 0, session_zero_cells(task)) + run_cells(client, 1, session_one_cells())
        scores = client.score(task)
        checks.append(("edited session is valid", scores["sessions"][0]["valid"]))
        checks.append(("unedited session fails with no_edit", scores["sessions"][1]["failure"] == "no_edit"))
        report(checks, scores, client.info())
        client.end_episode()
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
