from pathlib import Path

from src.loaders import load_all_courses


PROJECT_DIR = Path(__file__).resolve().parent
COURSES_DIR = PROJECT_DIR / "courses"


def main():
    records = load_all_courses(COURSES_DIR)

    print("\n" + "=" * 70)
    print("LOADER TEST SUMMARY")
    print("=" * 70)

    print(f"Total extracted records: {len(records)}")

    assert records, "No records were extracted."

    file_types = {
        record["file_type"]
        for record in records
    }

    courses = {
        record["course"]
        for record in records
    }

    print("File types:", sorted(file_types))
    print("Courses:", sorted(courses))

    assert {"pdf", "docx", "csv", "txt"}.issubset(
        file_types
    )

    assert {
        "course_1",
        "course_2",
        "course_3",
    }.issubset(courses)

    print("\nEXTRACTED RECORDS")
    print("=" * 70)

    for index, record in enumerate(records, start=1):
        print(f"\nRecord {index}")
        print(f"Course: {record['course']}")
        print(f"Source: {record['source']}")
        print(f"Type: {record['file_type']}")

        if "page" in record:
            print(f"Page: {record['page']}")

        if "paragraph" in record:
            print(f"Paragraph: {record['paragraph']}")

        if "row" in record:
            print(f"CSV row: {record['row']}")

        print("Text:")
        print(record["text"][:200])

    pdf_records = [
        r for r in records
        if r["file_type"] == "pdf"
    ]

    docx_records = [
        r for r in records
        if r["file_type"] == "docx"
    ]

    csv_records = [
        r for r in records
        if r["file_type"] == "csv"
    ]

    assert all("page" in r for r in pdf_records)
    assert all("paragraph" in r for r in docx_records)
    assert all("row" in r for r in csv_records)

    print("\n" + "=" * 70)
    print("All loader checks passed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()