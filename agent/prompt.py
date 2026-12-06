from dataclasses import dataclass

from data.task import Task

TOOL_NAME = "run_python"

TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Run a Python code cell in a persistent namespace and return its printed output.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "The Python code to run."}},
            "required": ["code"],
        },
    },
}

SYSTEM = """You edit the weights of a small target language model, without gradients, so that it performs a classification task. You work by writing Python code with the tool {tool}.

## Tool
{tool}(code) runs a Python code cell in a persistent namespace. torch and math are already imported. The printed output and the value of the last line are returned. Tensors print as a summary of their shape and statistics. Output longer than {output_limit} characters is cut.

## Kernel functions
These functions are available inside the namespace of {tool}. They are not tools: call them in the code you pass to {tool}. {tool} is the only tool. Prompts are input texts; the kernel wraps each one in the task prompt of the target model.
- inspect_model(full=False) -> dict: the architecture, the editable weights with their shapes, and the edit rank. With full=True, also every weight name.
- read_weights(name, rows=None) -> tensor: a copy of a weight with the current edits added. rows may be an int, a list of ints, or a slice.
- get_activations(prompts, layer, site="output") -> tensor [len(prompts), size]: activations at the last prompt token, one row per prompt. site="output" gives the output of the layer ([n, {hidden_size}]); site="mlp_input" gives the input of the layer's down-projection ([n, {intermediate_size}]).
- token_ids(text) -> list of int: the token ids of a text.
- run_target(prompts) -> list of str: the answers of the current edited target model.
- evaluate_support() -> dict {{"loss": float, "accuracy": float}}: loss and accuracy of the current edited target model on the examples.
- apply_edit(name, u, v) -> str: adds u @ v.T to the weight called name. u has shape [out, k] and v has shape [in, k].
- reset_target() -> str: removes all edits.
- final_edit() -> str: ends the episode with the current edits.

## Edits
- Allowed weights: model.layers.{{i}}.mlp.down_proj.weight for i from 0 to {last_layer}, each of shape [{hidden_size}, {intermediate_size}].
- The total rank of the edits on one weight is at most {rank}.

## Rules
- Autograd and gradient functions are disabled.
- At most {max_steps} tool calls. Each cell may run for at most {cell_timeout} seconds.
- The episode ends when you call final_edit(), when you reply without a tool call, or when a limit is reached. The edits in place at the end are tested on new prompts.
- An episode that ends without an edit counts as a failure."""

USER = """Target model: {name}, {n_layers} layers, hidden size {hidden_size}.

Task: the target model must answer each prompt with the correct code.
Allowed codes: {codes}

Examples:
{examples}

The target model is currently right on {right} of {total} examples. Your edits must make it give the correct code on these examples and on new prompts of the same task, where the edited model will be tested."""


@dataclass(frozen=True)
class PromptSettings:
    max_steps: int
    cell_timeout: float
    output_limit: int


def system_message(info: dict, settings: PromptSettings) -> str:
    architecture = info["architecture"]
    return SYSTEM.format(
        tool=TOOL_NAME,
        output_limit=settings.output_limit,
        last_layer=architecture["n_layers"] - 1,
        hidden_size=architecture["hidden_size"],
        intermediate_size=architecture["intermediate_size"],
        rank=info["edit_rank"],
        max_steps=settings.max_steps,
        cell_timeout=f"{settings.cell_timeout:g}",
    )


def mark(example, output: str) -> str:
    return "right" if output == example.code else "wrong"


def example_lines(task: Task, outputs: list[str]) -> str:
    return "\n".join(f'{index}. prompt: "{example.text}" | correct: {example.code} | model says: {output} ({mark(example, output)})'
                     for index, (example, output) in enumerate(zip(task.few_shot, outputs), start=1))


def user_message(info: dict, task: Task, outputs: list[str]) -> str:
    architecture = info["architecture"]
    return USER.format(
        name=info["model"],
        n_layers=architecture["n_layers"],
        hidden_size=architecture["hidden_size"],
        codes=", ".join(sorted(task.codes.values())),
        examples=example_lines(task, outputs),
        right=sum(output == example.code for example, output in zip(task.few_shot, outputs)),
        total=len(task.few_shot),
    )


def messages(info: dict, task: Task, outputs: list[str], settings: PromptSettings) -> list[dict]:
    return [
        {"role": "system", "content": system_message(info, settings)},
        {"role": "user", "content": user_message(info, task, outputs)},
    ]


def prompt_ids(tokenizer, conversation: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(conversation, tools=[TOOL], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tokenizer.encode(text, add_special_tokens=False)
