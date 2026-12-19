from reportlab.pdfgen import canvas
from docx import Document

from backend.app.services.document_reader import extract_text


# Create sample PDF
pdf = canvas.Canvas("sample.pdf")
pdf.drawString(100, 750, "DocuMind PDF Extraction Test")
pdf.drawString(100, 720, "PDF text extraction is working.")
pdf.save()


# Create sample DOCX
document = Document()
document.add_paragraph("DocuMind DOCX Extraction Test")
document.add_paragraph("Word document extraction is working.")
document.save("sample.docx")


# Test all three formats
for file_name in ["sample.txt", "sample.pdf", "sample.docx"]:
    print(f"\n--- Testing {file_name} ---")
    extracted_text = extract_text(file_name)
    print(extracted_text)

print("\nAll document extraction tests completed!")
