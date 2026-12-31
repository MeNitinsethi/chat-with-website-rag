import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from website_rag import (SAMPLE_PAGES, WebsiteRAG, chunk_text,
                         extract_links, extract_sitemap_urls, strip_html)


class TestWebsiteRag(unittest.TestCase):
    def setUp(self):
        self.rag = WebsiteRAG()
        for url, page in SAMPLE_PAGES.items():
            self.rag.add_page(url, page)
        self.rag.build_index()

    def test_strip_html(self):
        text = strip_html("<p>Hello <b>world</b></p><script>secret()</script>")
        self.assertEqual(text, "Hello world")

    def test_extract_links_absolute_and_deduped(self):
        links = extract_links('<a href="/a">x</a><a href="/a">y</a>', "https://example.com")
        self.assertEqual(links, ["https://example.com/a"])

    def test_sitemap(self):
        xml = "<urlset><url><loc>https://example.com/a</loc></url></urlset>"
        self.assertEqual(extract_sitemap_urls(xml), ["https://example.com/a"])

    def test_chunking(self):
        chunks = chunk_text(" ".join(f"word{i}" for i in range(200)))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunk_text(""), [])

    def test_search_finds_refund_page(self):
        hits = self.rag.search("refund seven days", k=2)
        self.assertTrue(hits)
        self.assertIn("example.com", hits[0][1]["url"])

    def test_answer_has_citations(self):
        answer = self.rag.answer("How long is the beginner course?")
        self.assertIn("[1]", answer)
        self.assertIn("Sources:", answer)
        self.assertIn("four weeks", answer)

    def test_unknown_question(self):
        self.assertIn("could not find", self.rag.answer("quantum bananas xyzzy"))

    def test_index_shapes(self):
        self.assertEqual(self.rag.matrix.shape[0], len(self.rag.chunks))
        self.assertGreater(len(self.rag.vocab), 10)


if __name__ == "__main__":
    unittest.main()
