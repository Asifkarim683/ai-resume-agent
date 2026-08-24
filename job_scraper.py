import requests
from bs4 import BeautifulSoup


def scrape_job_description(url: str) -> str:
    """
    Fetches a job posting URL and returns clean visible text content of the posting.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    }
    
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove non-content and layout tags
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "svg", "button", "iframe"]):
        tag.decompose()

    # Prefer main content containers if present
    main_content = soup.find("main") or soup.find("article") or soup.find("div", class_=lambda c: c and any(k in c.lower() for k in ["job-desc", "job_description", "description", "job-details", "details"]))
    target = main_content if main_content else soup.body or soup

    text = target.get_text(separator="\n")
    
    # Clean up whitespace and collapse empty lines
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned_text = "\n".join(lines)
    
    if len(cleaned_text) < 50:
        raise ValueError("Scraped job description is too short or blocked. The page may require JavaScript or authentication.")
        
    return cleaned_text


if __name__ == "__main__":
    url = "https://apna.co/job/jabalpur/human-resources-executive-552301528"
    try:
        content = scrape_job_description(url)
        print(f"Scraped {len(content)} characters from {url}:\n")
        print(content[:400] + "...")
    except Exception as e:
        print(f"Scraper error: {e}")