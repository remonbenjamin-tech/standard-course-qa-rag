from pathlib import Path

import gradio as gr

from src.rag_pipeline import CourseRAG


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_DIR / "chroma_db"

print("Starting Standard Course Q&A RAG System...")

rag = CourseRAG(DATABASE_DIR)


def ask_course(
    question: str,
    course: str,
):
    question = (question or "").strip()

    if not question:
        return (
            "Please enter a question.",
            "No sources."
        )

    result = rag.ask(
        question=question,
        course=course,
        top_k=4,
    )

    source_sections = []

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        source_sections.append(
            f"### Source {index}\n\n"
            f"**{source['citation']}**\n\n"
            f"{source['text']}\n\n"
            f"Semantic distance: "
            f"`{source['distance']:.4f}`"
        )

    if source_sections:
        sources = "\n\n---\n\n".join(
            source_sections
        )
    else:
        sources = (
            "No sufficiently relevant course "
            "sources were found."
        )

    return result["answer"], sources


with gr.Blocks(
    title="Standard Course Q&A RAG System"
) as demo:

    gr.Markdown(
        """
# Standard Course Q&A RAG System

Ask questions using the indexed course materials.

**Pipeline:** Course Materials → Chunking → MiniLM Embeddings → ChromaDB → Retrieval → FLAN-T5

The system generates an answer only when sufficiently
relevant course evidence is retrieved.
"""
    )

    with gr.Row():
        course = gr.Dropdown(
            choices=[
                "all",
                "course_1",
                "course_2",
                "course_3",
            ],
            value="all",
            label="Course",
        )

        question = gr.Textbox(
            label="Student Question",
            placeholder=(
                "Example: How does a TCP "
                "connection begin?"
            ),
            lines=2,
        )

    ask_button = gr.Button(
        "Ask",
        variant="primary",
    )

    answer = gr.Textbox(
        label="Answer",
        lines=4,
        interactive=False,
    )

    gr.Markdown("## Retrieved Sources")

    sources = gr.Markdown()

    gr.Examples(
        examples=[
            [
                "How does a TCP connection begin?",
                "course_1",
            ],
            [
                "What uniquely identifies each row "
                "in a database table?",
                "course_2",
            ],
            [
                "What is overfitting in machine learning?",
                "course_3",
            ],
            [
                "What is the capital of France?",
                "all",
            ],
        ],
        inputs=[
            question,
            course,
        ],
    )

    ask_button.click(
        fn=ask_course,
        inputs=[
            question,
            course,
        ],
        outputs=[
            answer,
            sources,
        ],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=True,
    )