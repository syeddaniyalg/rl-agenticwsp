import re
from dataclasses import dataclass

from agent.prompt import TOOL_NAME

CALL_OPEN = "<tool_call>"
CALL_PATTERN = re.compile(r"<tool_call>\s*<function=([^>\n]*)>(.*?)</function>\s*</tool_call>", re.DOTALL)
PARAMETER_PATTERN = re.compile(r"<parameter=([^>\n]*)>\n?(.*?)\n?</parameter>", re.DOTALL)
FORMAT_HINT = f"<tool_call>\n<function={TOOL_NAME}>\n<parameter=code>\n...\n</parameter>\n</function>\n</tool_call>"


@dataclass(frozen=True)
class ParsedReply:
    has_call: bool
    code: str | None = None
    error: str | None = None
    extra_calls: int = 0


def parse_reply(text: str) -> ParsedReply:
    if CALL_OPEN not in text:
        return ParsedReply(has_call=False)
    calls = CALL_PATTERN.findall(text)
    if not calls:
        return ParsedReply(True, error=f"The tool call could not be parsed. Use this format:\n{FORMAT_HINT}")
    name, body = calls[0]
    if name.strip() != TOOL_NAME:
        return ParsedReply(True, error=f"Unknown function '{name.strip()}'. The only tool is {TOOL_NAME}.")
    parameters = {key.strip(): value for key, value in PARAMETER_PATTERN.findall(body)}
    if "code" not in parameters:
        return ParsedReply(True, error=f"The tool call has no 'code' parameter. Use this format:\n{FORMAT_HINT}")
    return ParsedReply(True, code=parameters["code"], extra_calls=len(calls) - 1)
