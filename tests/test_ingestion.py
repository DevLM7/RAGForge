import io

import pytest
from docx import Document as WordDocument
from pypdf import PdfWriter

from ragforge.config import LoaderConfig
from ragforge.ingestion import FileLoader, public_html


@pytest.mark.parametrize(
    ("source", "body", "expected"),
    [
        ("note.txt", b"hello text", "hello text"),
        ("note.md", b"# Markdown", "Markdown"),
        ("note.json", b'{"value": 12}', '"value": 12'),
        ("note.csv", b"name,score\nDelta,10", "Delta | 10"),
        ("note.html", b"<head>hidden</head><article>visible</article>", "visible"),
    ],
)
def test_formats(source, body, expected):
    [doc] = FileLoader(LoaderConfig()).parse(source, body)
    assert expected in doc.text
    assert "hidden" not in doc.text


def test_docx_and_blank_pdf():
    loader = FileLoader(LoaderConfig())
    stream = io.BytesIO()
    word = WordDocument()
    word.add_paragraph("A DOCX paragraph")
    word.save(stream)
    [doc] = loader.parse("note.docx", stream.getvalue())
    assert doc.text == "A DOCX paragraph"
    writer = PdfWriter()
    writer.add_blank_page(90, 90)
    pdf = io.BytesIO()
    writer.write(pdf)
    with pytest.raises(ValueError, match="no extractable text"):
        loader.parse("blank.pdf", pdf.getvalue())


@pytest.mark.parametrize(
    "source,body",
    [
        ("bad.json", b"{"),
        ("bad.txt", b"\x00"),
        ("bad.docx", b"broken"),
        ("bad.pdf", b"broken"),
        ("bad.bin", b"binary"),
        ("empty.txt", b" \n"),
        ("big.txt", b"a" * 1025),
    ],
)
def test_rejects_unusable_documents(source, body):
    with pytest.raises(ValueError):
        FileLoader(LoaderConfig(max_bytes=1024)).parse(source, body)


def test_public_url_requires_opt_in_and_public_dns(monkeypatch):
    with pytest.raises(ValueError, match="disabled"):
        public_html("https://example.com", LoaderConfig())
    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.2", 443)),
        ],
    )
    with pytest.raises(ValueError, match="exclusively"):
        public_html("https://example.com", LoaderConfig(allow_urls=True))
    with pytest.raises(ValueError, match="allowlist"):
        public_html(
            "https://example.com", LoaderConfig(allow_urls=True, url_hosts=("example.org",))
        )
