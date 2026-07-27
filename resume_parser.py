from pypdf import PdfReader

def extract_resume_text(pdf_path: str) -> str:
    """
    Reads a PDF file and returns its raw text content.
    """
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


if __name__ == "__main__":
    # Quick manual test — replace with the path to your actual resume PDF
    resume_text = extract_resume_text("my_resume.pdf")
    print(resume_text)