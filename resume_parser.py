import io
from typing import Union
from pypdf import PdfReader


def extract_resume_text(source: Union[str, bytes, io.BytesIO]) -> str:
    """
    Reads a PDF from a filepath, raw bytes, or stream and returns its extracted text.
    """
    if isinstance(source, bytes):
        stream = io.BytesIO(source)
        reader = PdfReader(stream)
    elif isinstance(source, io.BytesIO):
        reader = PdfReader(source)
    elif isinstance(source, str):
        reader = PdfReader(source)
    else:
        raise ValueError(f"Unsupported resume source type: {type(source)}")

    pages_text = []
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            pages_text.append(extracted.strip())

    text = "\n\n".join(pages_text).strip()
    if not text:
        raise ValueError("Could not extract any readable text from the resume PDF. Ensure the PDF contains selectable text, not scanned images.")
    return text


if __name__ == "__main__":
    import os
    if os.path.exists("my_resume.pdf"):
        resume_text = extract_resume_text("my_resume.pdf")
        print(f"Extracted {len(resume_text)} characters from my_resume.pdf")
    else:
        print("my_resume.pdf not found for testing.")