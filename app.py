from pathlib import Path

import gradio as gr
import spaces

from src.chunking import chunk_records
from src.loaders import load_all_courses
from src.rag_pipeline import CourseRAG

from pathlib import Path

import gradio as gr

from src.rag_pipeline import CourseRAG


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_DIR / "chroma_db"
COURSES_DIR = PROJECT_DIR / "courses"

print("Starting Standard Course Q&A RAG System...")

rag = CourseRAG(DATABASE_DIR)

# Hugging Face Spaces does not include our local ChromaDB.
# Rebuild it automatically from the included synthetic courses.
if rag.vector_store.count() == 0:
    print("No vector database found. Building knowledge base...")

    records = load_all_courses(COURSES_DIR)

    chunks = chunk_records(
        records,
        chunk_size=120,
        overlap=30,
    )

    rag.vector_store.add_chunks(chunks)

    print(
        "Knowledge base ready:",
        rag.vector_store.count(),
        "chunks",
    )
else:
    print(
        "Existing knowledge base loaded:",
        rag.vector_store.count(),
        "chunks",
    )

@spaces.GPU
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
    demo.launch()