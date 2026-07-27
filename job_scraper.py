import requests
from bs4 import BeautifulSoup


def scrape_job_description(url: str) -> str:
    """
    Fetches a job posting URL and returns the visible text content of the page.
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove script/style tags — they're not real page content
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    # Collapse excessive blank lines
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


if __name__ == "__main__":
    # Replace with a real job posting URL to test
    url = "https://apna.co/job/jabalpur/human-resources-executive-552301528"
    print(scrape_job_description(url))