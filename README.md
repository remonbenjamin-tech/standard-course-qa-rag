# Standard Course Q&A RAG System

An end-to-end Retrieval-Augmented Generation (RAG) system that answers student questions from indexed course materials while preserving source attribution and refusing unsupported questions.

## Live Demo

**Try the public application:**  
https://huggingface.co/spaces/Remokhalil/standard-course-qa-rag

### Grounded Answer

![Grounded RAG answer](rag_demo.png)

### Retrieved Source Attribution

![Retrieved source attribution](rag_demo_2.png)
## Project Objective

The project builds a searchable knowledge base for multiple courses and supports student Q&A over course materials in PDF, DOCX, CSV, and TXT formats.

The system combines document extraction, text cleaning, overlapping chunks, semantic embeddings, a persistent vector database, semantic retrieval, an LLM, source attribution, and a Gradio interface.

## Architecture

```text
PDF / DOCX / CSV / TXT
        |
        v
Extraction + Cleaning
        |
        v
120-word Chunks + 30-word Overlap
        |
        v
all-MiniLM-L6-v2 Embeddings
        |
        v
ChromaDB Vector Database
        |
        v
Semantic Retrieval + Course Filter
        |
        v
Cosine-Distance Relevance Gate <= 0.65
        |
        v
FLAN-T5-small
        |
        v
Grounded Answer + Source Attribution
```

## Supported Course Materials

The ingestion pipeline supports four file types:

| File type | Library | Preserved source metadata |
|---|---|---|
| PDF | pypdf | Course, filename, page number |
| DOCX | python-docx | Course, filename, paragraph number |
| CSV | pandas | Course, filename, CSV row number |
| TXT | Python text reader | Course, filename |

The repository includes synthetic demonstration materials across three courses so the pipeline can be tested without publishing private or copyrighted course content.

## Demonstration Courses

```text
courses/
|-- course_1/
|   |-- networking_basics.pdf
|   `-- network_notes.txt
|
|-- course_2/
|   |-- database_fundamentals.docx
|   `-- database_glossary.csv
|
`-- course_3/
    `-- machine_learning.txt
```

The sample knowledge base produced **11 extracted records** across the four supported file types.

## Text Extraction and Cleaning

`src/loaders.py` loads the three course directories, extracts content from each supported format, cleans whitespace, and preserves source metadata required for later citations.

The loader test verifies:

- PDF page metadata
- DOCX paragraph metadata
- CSV row metadata
- TXT source metadata
- Course name and source filename
- All four supported formats

## Chunking Strategy

`src/chunking.py` uses word-based overlapping chunks.

Default configuration:

- **Chunk size:** 120 words
- **Overlap:** 30 words

Each chunk preserves the original source metadata and receives a unique `chunk_id`.

A controlled chunking test verifies that the overlap is preserved correctly between adjacent chunks.

## Embeddings

The system uses:

`sentence-transformers/all-MiniLM-L6-v2`

The embedding model converts chunks and student questions into normalized semantic vectors for similarity search.

## Vector Database

The project uses **ChromaDB** with persistent local storage.

`build_knowledge_base.py` performs the complete indexing workflow:

1. Load course materials.
2. Extract and clean content.
3. Split records into overlapping chunks.
4. Create MiniLM embeddings.
5. Store documents, vectors, and metadata in ChromaDB.

For the synthetic demonstration dataset, the vector database contains **11 chunks**.

## Semantic Retrieval

`src/vector_store.py` provides semantic search over the ChromaDB collection.

The retriever supports:

- Top-k semantic search
- Course-specific filtering
- Cosine-distance ranking
- Retrieval of chunk text and source metadata

Verified retrieval examples include:

| Question | Top source |
|---|---|
| How does a TCP connection begin? | `course_1 / networking_basics.pdf / page 1` |
| What uniquely identifies each row in a database table? | `course_2 / database_fundamentals.docx / paragraph 2` |
| What is overfitting in machine learning? | `course_3 / machine_learning.txt` |

## LLM Generation

The answer-generation component uses:

`google/flan-t5-small`

`src/generator.py` loads FLAN-T5 directly with `AutoTokenizer` and `AutoModelForSeq2SeqLM` and performs deterministic CPU generation.

The prompt instructs the model to answer only from the retrieved course context and not invent unsupported facts.

## Hallucination Protection

The RAG pipeline applies an explicit semantic relevance gate before generation.

```text
MAX_DISTANCE = 0.65
```

With cosine distance, lower values indicate a stronger semantic match.

Only retrieved chunks with distance **<= 0.65** are provided to the LLM. If no chunk passes the threshold, the LLM is not called and the system returns:

> I could not find enough information in the course materials.

This behavior was verified with the deliberately unsupported question:

```text
What is the capital of France?
```

The retriever returned weak matches with distances above the threshold, resulting in **0 relevant chunks**, so the system refused the question instead of answering from the pretrained language model's outside knowledge.

## Source Attribution

Every displayed source contains the available location metadata.

Examples:

```text
course_1 | networking_basics.pdf | page 1
```

```text
course_2 | database_fundamentals.docx | paragraph 2
```

For CSV content, the citation also preserves the original row number.

## Verified End-to-End Examples

### Networking

**Question**

```text
How does a TCP connection begin?
```

**Answer**

```text
A three-way handshake.
```

**Source**

```text
course_1 | networking_basics.pdf | page 1
```

**Semantic distance:** 0.3454

### Database

**Question**

```text
What uniquely identifies each row in a database table?
```

**Answer**

```text
A primary key.
```

**Top source**

```text
course_2 | database_fundamentals.docx | paragraph 2
```

**Semantic distance:** 0.2023

### Machine Learning

**Question**

```text
What is overfitting in machine learning?
```

**Answer**

```text
A model learns the training data too specifically and performs poorly on new data.
```

**Source**

```text
course_3 | machine_learning.txt
```

**Semantic distance:** 0.3845

### Unsupported Question

**Question**

```text
What is the capital of France?
```

**Answer**

```text
I could not find enough information in the course materials.
```

No source is displayed because no retrieved chunk passes the relevance threshold.

## Gradio Application

`app.py` provides an interactive Gradio interface with:

- Course selector: `all`, `course_1`, `course_2`, `course_3`
- Student-question input
- Grounded answer output
- Retrieved source sections
- Semantic distances
- Example questions

To start the local application:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

## Project Structure

```text
standard-course-qa-rag/
|
|-- app.py
|-- build_knowledge_base.py
|-- create_sample_courses.py
|-- test_loaders.py
|-- test_chunking.py
|-- test_retrieval.py
|-- test_rag.py
|-- requirements.txt
|-- .gitignore
|-- README.md
|
|-- courses/
|   |-- course_1/
|   |-- course_2/
|   `-- course_3/
|
`-- src/
    |-- loaders.py
    |-- chunking.py
    |-- vector_store.py
    |-- generator.py
    `-- rag_pipeline.py
```

The local `chroma_db/` directory and Python virtual environment are excluded from Git.

## Installation

### 1. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

### 2. Activate it in PowerShell

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## Build the Demonstration Knowledge Base

Generate the synthetic course files:

```powershell
python create_sample_courses.py
```

Build the ChromaDB knowledge base:

```powershell
python build_knowledge_base.py
```

## Run the Tests

```powershell
python test_loaders.py
python test_chunking.py
python test_retrieval.py
python test_rag.py
```

The final test should end with:

```text
All end-to-end RAG checks passed successfully.
```

## Run the Application

```powershell
python app.py
```

## Technologies

- Python 3.11
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- `all-MiniLM-L6-v2`
- FLAN-T5-small
- ChromaDB
- Gradio
- pypdf
- python-docx
- pandas
- ReportLab

## Requirements Mapping

| Project requirement | Implementation |
|---|---|
| 3 courses | `course_1`, `course_2`, `course_3` |
| PDF, CSV, DOCX, TXT | Dedicated multi-format loaders |
| Extract and clean text | `src/loaders.py` |
| Chunk content | 120-word chunks with 30-word overlap |
| Embeddings | `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Retriever | Semantic top-k search + course filter |
| LLM | FLAN-T5-small |
| Grounded answers | Retrieved context + 0.65 relevance gate |
| Source attribution | Course, filename, page/paragraph/row |
| Deployment UI | Gradio |

## Limitations

- The included materials are synthetic demonstrations, not real course content.
- The `0.65` relevance threshold was validated on the current sample set; a larger real corpus should be evaluated and may require calibration.
- FLAN-T5-small is intentionally lightweight for local CPU use and may produce terse answers.
- Text extraction from scanned/image-only PDFs would require OCR, which is not included in the current implementation.
- The vector database is built locally and should be rebuilt when course materials change.

## Privacy and Course Materials

Do not publish private, licensed, or copyrighted course materials unless redistribution is permitted.

For a public portfolio deployment, use synthetic or openly licensed demonstration content and keep private course files outside the public repository.

## Author

**Remon Khalil**

Personal Retrieval-Augmented Generation and NLP learning project.


