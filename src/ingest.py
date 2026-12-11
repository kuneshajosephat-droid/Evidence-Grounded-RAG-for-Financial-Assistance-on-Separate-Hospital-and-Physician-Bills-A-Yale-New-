
from pathlib import Path
import json
import re
import pymupdf

## Project paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "Documents"
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


## PDFs used for semantic retrieval


PDF_SOURCES = {
    "financial_assistance_policy":
        "ENG226 YNHHS Financial Assistance Program Policyapprv 22825 (2).pdf",

    "summary_and_application":
        "F6304_FAP_Plain_Language_Summary_and_Application_040125.pdf",

    "eligibility_guidelines":
        "YNHHS Financial Assistance Programs and Eligibility Guidelines.pdf",
}


## Clean extracted PDF text

def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving useful content.
    """
    import html

    # Convert escaped HTML to normal HTML characters
    text = html.unescape(text)

    # Basic character cleaning
    text = text.replace("\x00", " ")
    text = text.replace("\xa0", " ")

    # Keep visible hyperlink text, remove the <a> markup
    text = re.sub(
        r"<a\b[^>]*>(.*?)</a>",
        r"\1",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Remove any other HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalise whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


## Extract each PDF page separately

def extract_pdf_pages(pdf_path: Path, source_id: str):
    pages = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text")
            text = clean_text(text)

            if not text:
                continue

            pages.append(
                {
                    "source_id": source_id,
                    "source_file": pdf_path.name,
                    "page": page_number,
                    "text": text,
                }
            )

    return pages


## Chunk text using overlapping words

def chunk_text(
    text: str,
    chunk_size: int = 220,
    overlap: int = 40
):
    """
    Split text into overlapping word-based chunks.

    chunk_size = maximum number of words per chunk
    overlap    = number of words shared with next chunk
    """

    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end]).strip()

        if chunk:
            chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


## Build chunks while preserving source metadata

def build_chunks(pages):
    chunks = []

    for page in pages:

        page_chunks = chunk_text(page["text"])

        for chunk_number, chunk in enumerate(
            page_chunks,
            start=1
        ):

            chunk_id = (
                f'{page["source_id"]}'
                f'_p{page["page"]:03d}'
                f'_c{chunk_number:03d}'
            )

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source_id": page["source_id"],
                    "source_file": page["source_file"],
                    "page": page["page"],
                    "chunk_number": chunk_number,
                    "text": chunk,
                }
            )

    return chunks


## Run ingestion


def main():

    print("=" * 70)
    print("YNHHS RAG - DOCUMENT INGESTION")
    print("=" * 70)

    all_pages = []
    all_chunks = []

    for source_id, filename in PDF_SOURCES.items():

        pdf_path = DOCUMENTS_DIR / filename

        print(f"\nProcessing: {filename}")

        if not pdf_path.exists():
            print(f"ERROR: File not found:")
            print(pdf_path)
            continue

        pages = extract_pdf_pages(
            pdf_path=pdf_path,
            source_id=source_id
        )

        chunks = build_chunks(pages)

        all_pages.extend(pages)
        all_chunks.extend(chunks)

        print(f"Pages extracted : {len(pages)}")
        print(f"Chunks created  : {len(chunks)}")

    ## Save page-level extraction
   
    pages_path = DATA_DIR / "pdf_pages.json"

    with pages_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            all_pages,
            file,
            ensure_ascii=False,
            indent=2
        )

    ## Save retrieval chunks
  
    chunks_path = DATA_DIR / "chunks.json"

    with chunks_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    ## Summary
    

    print("\n" + "=" * 70)
    print("INGESTION COMPLETE")
    print("=" * 70)

    print(f"Total extracted pages : {len(all_pages)}")
    print(f"Total chunks          : {len(all_chunks)}")

    print(f"\nSaved:")
    print(pages_path)
    print(chunks_path)

    # Preview several chunks
    print("\n" + "=" * 70)
    print("SAMPLE CHUNKS")
    print("=" * 70)

    for chunk in all_chunks[:3]:

        print("\nChunk ID :", chunk["chunk_id"])
        print("Source   :", chunk["source_file"])
        print("Page     :", chunk["page"])

        preview = chunk["text"][:500]

        print("\n", preview)

        print("\n" + "-" * 70)


if __name__ == "__main__":
    main()