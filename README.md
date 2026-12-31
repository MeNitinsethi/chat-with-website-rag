# Chat With a Website (RAG)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/chat-with-website-rag/blob/main/notebook.ipynb)

## The story (in plain words)

Imagine a course website with fifty pages and a visitor asking: how long is the course, what is the refund policy? Nobody wants to read fifty pages. This project reads the pages for them: it strips HTML to clean text, cuts text into overlapping chunks, indexes chunks with TF-IDF (a classic way to score how relevant words are), retrieves the best chunks for a question, and answers with numbered citations so the reader can verify the source.

## Why this matters

This is the core idea behind modern document chatbots (RAG), built without any paid API so you can see every moving part instead of treating it as magic.

## Where else can this be used?

Help centres, product manuals, policy documents, internal wikis, course FAQs - anywhere answers must come from your own pages, not from a model's memory.

## How to explain this project in an interview

Say: 'I built retrieval-augmented generation from scratch: HTML cleaning, chunking, TF-IDF vectors, cosine similarity search, and cited extractive answers. Citations matter because users must be able to check the source.' Only fetch pages you own or are allowed to use; respect robots.txt and site terms. The optional fetch_url helper is documented but tests run offline on sample pages.

## Roadmap

1. Strip HTML and extract links/sitemap URLs
2. Chunk text with overlap
3. Build a TF-IDF index with NumPy
4. Retrieve by cosine similarity
5. Answer with citations

## How to run

```bash
pip install -r requirements.txt
python src/website_rag.py
python -m unittest discover -s tests -v
```

Or open `notebook.ipynb` - it contains the full standalone code, a live demo,
and saved outputs. No paid APIs are used; only the Python standard library
and NumPy.

## Project structure

```text
chat-with-website-rag/
  README.md
  notebook.ipynb
  requirements.txt
  src/website_rag.py
  tests/test_website_rag.py
```

## Limitations

This is an original beginner teaching project, deliberately small and
transparent. It favours clear, traceable logic over scale or cleverness.
