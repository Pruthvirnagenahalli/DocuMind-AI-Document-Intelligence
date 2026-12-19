
from backend.app.services.document_processor import (
    extract_pdf_pages,
    create_document_chunks
)

# Step 1: Extract PDF pages
pages = extract_pdf_pages("sample.pdf")

print("TOTAL PAGES:", len(pages))

# Step 2: Convert pages into chunks
chunks = create_document_chunks(
    pages,
    chunk_size=50,
    overlap=10
)

# Step 3: Display chunks
for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}")
    print("Page Number:", chunk["page_number"])
    print("Text:", chunk["chunk_text"])

print("\nTOTAL CHUNKS:", len(chunks))
