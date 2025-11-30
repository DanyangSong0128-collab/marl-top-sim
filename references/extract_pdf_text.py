#!/usr/bin/env python
"""Extract text from PDF files and save to text files."""
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    print("Error: pypdf not installed. Run: pip install pypdf")
    sys.exit(1)


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract all text from a PDF file."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            text += f"\n\n--- Page {page_num} ---\n\n"
            text += page_text
        return text
    except Exception as e:
        return f"Error extracting text: {e}"


def main():
    ref_dir = Path(__file__).parent
    pdf_files = list(ref_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in references directory")
        return
    
    for pdf_path in pdf_files:
        print(f"Extracting text from: {pdf_path.name}")
        text = extract_pdf_text(pdf_path)
        
        # Save to .txt file
        txt_path = pdf_path.with_suffix('.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(text)
        
        print(f"  Saved to: {txt_path.name}")
        print(f"  Length: {len(text)} characters")
        print()


if __name__ == '__main__':
    main()


