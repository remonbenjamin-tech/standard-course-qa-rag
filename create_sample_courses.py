from pathlib import Path

import pandas as pd
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


PROJECT_DIR = Path(__file__).resolve().parent
COURSES_DIR = PROJECT_DIR / "courses"


def create_course_1():
    folder = COURSES_DIR / "course_1"
    folder.mkdir(parents=True, exist_ok=True)

    # PDF example
    pdf_path = folder / "networking_basics.pdf"

    pdf = canvas.Canvas(str(pdf_path), pagesize=A4)

    pdf.drawString(
        60,
        800,
        "Computer Networking - Course 1",
    )
    pdf.drawString(
        60,
        770,
        "TCP provides reliable, connection-oriented communication.",
    )
    pdf.drawString(
        60,
        740,
        "A TCP connection begins with a three-way handshake.",
    )

    pdf.showPage()

    pdf.drawString(
        60,
        800,
        "UDP is connectionless and does not guarantee delivery.",
    )
    pdf.drawString(
        60,
        770,
        "DNS translates domain names into IP addresses.",
    )

    pdf.save()

    # TXT example
    txt_path = folder / "network_notes.txt"

    txt_path.write_text(
        "A router forwards packets between different networks.\n"
        "A switch connects devices within a local network.\n"
        "IPv4 addresses contain 32 bits.",
        encoding="utf-8",
    )


def create_course_2():
    folder = COURSES_DIR / "course_2"
    folder.mkdir(parents=True, exist_ok=True)

    # DOCX example
    docx_path = folder / "database_fundamentals.docx"

    document = Document()

    document.add_heading(
        "Database Fundamentals - Course 2",
        level=1,
    )

    document.add_paragraph(
        "A primary key uniquely identifies each row in a table."
    )

    document.add_paragraph(
        "A foreign key creates a relationship between tables."
    )

    document.add_paragraph(
        "Normalization reduces unnecessary data duplication."
    )

    document.save(docx_path)

    # CSV example
    csv_path = folder / "database_glossary.csv"

    dataframe = pd.DataFrame(
        [
            {
                "term": "SQL",
                "definition":
                    "A language used to query and manage relational databases.",
            },
            {
                "term": "Index",
                "definition":
                    "A database structure that can speed up data retrieval.",
            },
            {
                "term": "Transaction",
                "definition":
                    "A logical unit of database operations.",
            },
        ]
    )

    dataframe.to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )


def create_course_3():
    folder = COURSES_DIR / "course_3"
    folder.mkdir(parents=True, exist_ok=True)

    # TXT example
    txt_path = folder / "machine_learning.txt"

    txt_path.write_text(
        "Machine Learning - Course 3\n\n"
        "Supervised learning uses labeled training examples.\n"
        "Unsupervised learning discovers patterns without labeled targets.\n"
        "Overfitting occurs when a model learns the training data "
        "too specifically and performs poorly on new data.\n"
        "Cross-validation helps estimate how well a model "
        "generalizes to unseen data.",
        encoding="utf-8",
    )


def main():
    create_course_1()
    create_course_2()
    create_course_3()

    print("Sample course materials created successfully.")

    for file_path in sorted(COURSES_DIR.rglob("*")):
        if file_path.is_file():
            print(file_path.relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()