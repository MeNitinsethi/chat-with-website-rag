"""Chat With a Website (RAG) - answer questions from web pages, with citations.

Original beginner project. Standard library + NumPy only. No paid APIs.
RAG = Retrieval-Augmented Generation. Here retrieval is classic TF-IDF and
the "generation" is an extractive, cited answer, so it runs fully offline.
Only fetch pages you own or are allowed to use; respect robots.txt and terms.
"""
import html as html_lib
import math
import re
import urllib.request
from collections import Counter
from urllib.parse import urljoin

import numpy as np

SAMPLE_PAGES = {
    "https://example.com/about": """<html><head><title>About</title></head><body>
      <h1>About Unwrapping AI</h1><p>Unwrapping AI teaches machine learning in
      plain English with small projects. Lessons cover regression, trees and
      neural networks.</p><a href="/courses">Courses</a></body></html>""",
    "https://example.com/courses": """<html><body><h1>Courses</h1>
      <p>The beginner course runs for four weeks and includes a CSV analyst
      project and a website chatbot project. Fees are refundable for seven
      days.</p><a href="/about">About</a></body></html>""",
    "https://example.com/support": """<html><body><h1>Support</h1>
      <p>Support replies within one working day. For refunds, email the team
      with your order id within seven days of purchase.</p></body></html>""",
}

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and",
             "what", "how", "does", "do", "i", "me", "on", "with", "it"}


def strip_html(page_html):
    """Remove scripts/styles/tags and return clean readable text."""
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", page_html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def extract_links(page_html, base_url=""):
    """Return absolute links found in href attributes, de-duplicated in order."""
    seen, links = set(), []
    for href in re.findall(r'href=["\']([^"\']+)["\']', page_html, flags=re.I):
        url = urljoin(base_url, href.strip())
        if url.startswith("http") and url not in seen:
            seen.add(url)
            links.append(url)
    return links


def extract_sitemap_urls(sitemap_xml):
    """Pull every <loc> URL out of a sitemap.xml document."""
    return [u.strip() for u in re.findall(r"<loc>(.*?)</loc>", sitemap_xml, flags=re.S)]


def chunk_text(text, size=280, overlap=60):
    """Split text into overlapping word chunks so answers keep context."""
    words = text.split()
    if not words:
        return []
    step = max(1, size // 6 - overlap // 6)  # roughly size/6 words per chunk
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + step + overlap // 6])
        if chunk:
            chunks.append(chunk)
        if start + step >= len(words):
            break
    return chunks


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def fetch_url(url, timeout=10):
    """Optional live fetch (not used in tests). Check robots.txt/terms first."""
    request = urllib.request.Request(url, headers={"User-Agent": "beginner-rag-demo/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="ignore")


class WebsiteRAG:
    """Index pages with TF-IDF, retrieve best chunks, answer with citations."""

    def __init__(self):
        self.chunks = []      # list of {"url":..., "text":...}
        self.vocab = []
        self.matrix = None    # TF-IDF matrix, rows = chunks

    def add_page(self, url, page_html):
        for chunk in chunk_text(strip_html(page_html)):
            self.chunks.append({"url": url, "text": chunk})
        return self

    def build_index(self):
        docs = [tokenize(c["text"]) for c in self.chunks]
        self.vocab = sorted({w for doc in docs for w in doc})
        index = {w: i for i, w in enumerate(self.vocab)}
        doc_freq = Counter(w for doc in docs for w in set(doc))
        n = max(len(docs), 1)
        idf = np.array([math.log((1 + n) / (1 + doc_freq[w])) + 1.0 for w in self.vocab])
        matrix = np.zeros((len(docs), len(self.vocab)))
        for row, doc in enumerate(docs):
            for word, count in Counter(doc).items():
                matrix[row, index[word]] = count
            if doc:
                matrix[row] /= len(doc)
        self.matrix = matrix * idf
        self._idf = idf
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        self.matrix = self.matrix / np.where(norms == 0, 1, norms)
        return self

    def search(self, query, k=3):
        """Return top-k (score, chunk) pairs by cosine similarity."""
        if self.matrix is None:
            self.build_index()
        index = {w: i for i, w in enumerate(self.vocab)}
        vector = np.zeros(len(self.vocab))
        for word in tokenize(query):
            if word in index:
                vector[index[word]] += 1
        vector = vector * self._idf
        norm = np.linalg.norm(vector)
        if norm == 0 or not len(self.chunks):
            return []
        scores = self.matrix @ (vector / norm)
        order = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), self.chunks[i]) for i in order if scores[i] > 0]

    def answer(self, query, k=2):
        """Extractive answer: best matching sentences plus numbered citations."""
        hits = self.search(query, k=k)
        if not hits:
            return "I could not find that on the indexed pages. Try different words."
        lines, sources = [], []
        for number, (_score, chunk) in enumerate(hits, start=1):
            lines.append(f"{chunk['text']} [{number}]")
            sources.append(f"[{number}] {chunk['url']}")
        return " ".join(lines) + "\nSources:\n" + "\n".join(sources)


def demo():
    rag = WebsiteRAG()
    for url, page in SAMPLE_PAGES.items():
        rag.add_page(url, page)
        print(url, "links:", extract_links(page, url))
    rag.build_index()
    print(f"Indexed {len(rag.chunks)} chunks, vocabulary {len(rag.vocab)} words.")
    for question in ["How long is the beginner course?",
                     "What is the refund policy?",
                     "What topics do lessons cover?"]:
        print("\nQ:", question)
        print("A:", rag.answer(question))


if __name__ == "__main__":
    demo()
