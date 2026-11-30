import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


MODEL_ID = "google/flan-t5-small"

FALLBACK = (
    "I could not find enough information "
    "in the course materials."
)


class CourseAnswerGenerator:
    def __init__(self):
        print("Loading answer-generation model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_ID
        )

        self.model.eval()

        print("Answer-generation model loaded.")
        print("Generation device: CPU")

    def generate(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> str:

        question = question.strip()

        if not question:
            return "Please enter a question."

        if not retrieved_chunks:
            return FALLBACK

        context_parts = []

        for index, result in enumerate(
            retrieved_chunks,
            start=1,
        ):
            context_parts.append(
                f"[Source {index}]\n"
                f"{result['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
Answer the student's question using only the
course material below.

Rules:
1. Use only information explicitly present in
   the supplied course material.
2. Do not use outside knowledge.
3. Do not invent facts.
4. If the supplied material does not contain
   enough information, answer exactly:
   {FALLBACK}
5. Give a concise factual answer.

COURSE MATERIAL:

{context}

QUESTION:
{question}

ANSWER:
""".strip()

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                num_beams=1,
            )

        answer = self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
        ).strip()

        if not answer:
            return FALLBACK

        return answer