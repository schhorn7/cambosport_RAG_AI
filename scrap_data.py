import os
import time
import requests
from bs4 import BeautifulSoup
import trafilatura

# Target output folder
OUTPUT_DIR = "data/sample_docs/news_articles/articles_txt"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}


def clean_filename(title):
    """Utility to make article titles safe for OS file names."""
    safe_title = "".join(c for c in title if c.isalnum()
                         or c in (" ", "_", "-")).rstrip()
    return safe_title.replace(" ", "_")[:50]


def scrape_phnom_penh_post_sports(max_pages=5):
    base_url = "https://phnompenhpost.com/category/sport"
    article_links = set()

    print("--- STEP 1: Collecting Article URLs ---")
    for page in range(1, max_pages + 1):
        page_url = f"{base_url}?page={page}" if page > 1 else base_url
        print(f"Fetching category page {page}: {page_url}")

        try:
            res = requests.get(page_url, headers=HEADERS, timeout=10)
            if res.status_code != 200:
                print(f"Skipping page {page}, HTTP Status: {res.status_code}")
                continue

            soup = BeautifulSoup(res.text, 'html.parser')

            # Find all links pointing to sports articles
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if '/sport/' in href:
                    full_link = href if href.startswith(
                        'http') else f"https://phnompenhpost.com{href}"
                    article_links.add(full_link)

            time.sleep(1)  # Politeness delay

        except Exception as e:
            print(f"Error reading page {page}: {e}")

    print(f"\nFound {len(article_links)} unique article links.\n")
    print("--- STEP 2: Extracting & Writing .txt Files with Headers ---")

    saved_count = 0
    for idx, url in enumerate(article_links, start=1):
        try:
            # Download full article content
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                continue

            content = trafilatura.extract(
                downloaded, include_links=False, include_images=False)
            meta = trafilatura.extract_metadata(downloaded)

            if content and meta and meta.title:
                title = meta.title.strip()
                date = str(meta.date) if meta.date else "2026-N/A"
                author = meta.author if meta.author else "Phnom Penh Post"

                # Filter for articles from 2026
                if "2026" not in date:
                    continue

                # Format Method 2 Header .txt format
                header_text = (
                    f"TITLE: {title}\n"
                    f"DATE: {date}\n"
                    f"URL: {url}\n"
                    f"SOURCE: Phnom Penh Post\n"
                    f"AUTHOR: {author}\n"
                    f"---\n"
                    f"{content}\n"
                )

                # Save to individual .txt file
                safe_title = clean_filename(title)
                filename = f"article_{idx:03d}_{safe_title}.txt"
                filepath = os.path.join(OUTPUT_DIR, filename)

                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(header_text)

                print(f"[{idx}/{len(article_links)}] Saved: {filename}")
                saved_count += 1

            time.sleep(1)  # Politeness delay between article downloads

        except Exception as e:
            print(f"Error processing {url}: {e}")

    print(
        f"\nDone! Successfully saved {saved_count} .txt files in '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    scrape_phnom_penh_post_sports(max_pages=5)
