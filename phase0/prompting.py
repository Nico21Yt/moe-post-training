from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RenderedPrompt:
    text: str
    spans: dict[str, list[tuple[int, int]]]


class SpanBuilder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans = {"template": [], "prompt_content": [], "answer": []}
        self.pos = 0

    def add(self, text: str, kind: str) -> None:
        start = self.pos
        self.parts.append(text)
        self.pos += len(text)
        if text:
            self.spans[kind].append((start, self.pos))

    def build(self) -> RenderedPrompt:
        return RenderedPrompt("".join(self.parts), self.spans)


def render_example(example: dict, answer_mode: str = "short") -> RenderedPrompt:
    b = SpanBuilder()
    b.add("Question: ", "template")
    b.add(example["question"], "prompt_content")
    b.add("\n", "template")
    if example["choices"]:
        for choice in example["choices"]:
            b.add(f"{choice['label']}. ", "template")
            b.add(choice["text"], "prompt_content")
            b.add("\n", "template")
    b.add("Answer: ", "template")
    if answer_mode not in {"short", "full"}:
        raise ValueError(f"Unknown answer mode: {answer_mode}")
    answer = example["short_answer"] if answer_mode == "short" else example.get("full_answer")
    if answer is None:
        raise ValueError(f"No full answer available for {example['dataset']}")
    b.add(str(answer), "answer")
    return b.build()

