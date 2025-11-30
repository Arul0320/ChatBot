import pdfplumber
from typing import List

def extract_text_from_pdf(file_path: str) -> str:
    """Return full extracted text from a PDF file."""
    text_parts: List[str] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n\n".join(text_parts)

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python extract_text.py <pdf-path>")
        sys.exit(1)
    path = sys.argv[1]
    print(extract_text_from_pdf(path)[:1000])
