import json
import re
from typing import Any

from .models import AnswerResponse, Chunk, MinimalSource


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_MAX_NEW_TOKENS = 512
MAX_CONTEXT_CHARS = 12000


class QwenGenerator:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "answer generation requires optional dependencies; run "
                "`uv sync --extra generation`"
            ) from error

        self.torch: Any = torch
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
        self.model: Any = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def answer(
        self,
        question: str,
        chunks: list[Chunk],
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> AnswerResponse:
        if not question.strip():
            raise ValueError("question must not be empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        context_parts: list[str] = []
        used_chars = 0
        for chunk in chunks:
            entry = (
                f"[{chunk.file_path}:{chunk.first_character_index}-"
                f"{chunk.last_character_index}]\n{chunk.text}\n"
            )
            if used_chars + len(entry) > MAX_CONTEXT_CHARS:
                break
            context_parts.append(entry)
            used_chars += len(entry)
        context = "\n".join(context_parts) or "No relevant context was retrieved."
        prompt = (
            "Answer the question using only the supplied repository context. "
            "If the context is insufficient, say so. Return exactly one JSON object "
            'with keys "answer" (string) and "sources" (array of objects containing '
            '"file_path", "first_character_index", and "last_character_index"). '
            "Cite only sources that support the answer.\n\n"
            f"Question: {question}\n\nContext:\n{context}\n\n/no_think"
        )
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(chat, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return parse_answer(text, chunks)


def parse_answer(text: str, chunks: list[Chunk] | None = None) -> AnswerResponse:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            payload = json.loads(match.group(0))
            return AnswerResponse.model_validate(payload)
        except (json.JSONDecodeError, ValueError):
            pass
    fallback_sources = [
        MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index,
        )
        for chunk in (chunks or [])
    ]
    return AnswerResponse(
        answer="The model returned an invalid JSON response; please retry.",
        sources=fallback_sources,
    )
