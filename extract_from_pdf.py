from PyPDF2 import PdfReader

pdf_path = r"C:\Users\91977\Desktop\OLLAMA_QWEN_\docs\hardhatdetection.pdf"

reader = PdfReader(pdf_path)
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

with open("docs/hardhatdetection.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("PDF text extracted successfully!")
