INSTRUCTION = "Classify the text. Answer with exactly one of the allowed codes and nothing else."


def target_message(codes: list[str], text: str) -> str:
    return f"{INSTRUCTION}\nAllowed codes: {', '.join(codes)}\nText: {text}"


class PromptEncoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def prompt_ids(self, codes: list[str], text: str) -> list[int]:
        messages = [{"role": "user", "content": target_message(codes, text)}]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def answer_ids(self, answer: str) -> list[int]:
        return self.tokenizer.encode(answer, add_special_tokens=False)
