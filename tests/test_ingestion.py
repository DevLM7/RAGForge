import io
import socket

import pytest
from docx import Document as WordDocument
from pypdf import PdfWriter

from ragforge import ingestion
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


def test_pdf_distinguishes_page_limit_and_encryption():
    loader = FileLoader(LoaderConfig(max_pages=1))
    writer = PdfWriter()
    writer.add_blank_page(90, 90)
    writer.add_blank_page(90, 90)
    pdf = io.BytesIO()
    writer.write(pdf)
    with pytest.raises(ValueError, match=r"PDF has 2 pages\. .*page limit is 1\."):
        loader.parse("long.pdf", pdf.getvalue())

    writer.encrypt("test-password")
    encrypted = io.BytesIO()
    writer.write(encrypted)
    with pytest.raises(ValueError, match="This PDF is encrypted"):
        loader.parse("encrypted.pdf", encrypted.getvalue())


def test_docx_limits_expanded_table_cells(monkeypatch):
    loader = FileLoader(LoaderConfig())
    word = WordDocument()
    table = word.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(1, 1)).text = "Harbor"
    stream = io.BytesIO()
    word.save(stream)
    [document] = loader.parse("atlas.docx", stream.getvalue())
    assert document.text == "Harbor | Harbor\nHarbor | Harbor"
    monkeypatch.setattr(ingestion, "MAX_DOCX_CELLS", 1)
    with pytest.raises(ValueError, match="table exceeds the cell limit"):
        loader.parse("atlas.docx", stream.getvalue())


def test_html_preserves_text_and_entities_after_the_last_tag():
    loader = FileLoader(LoaderConfig())
    [document] = loader.parse("atlas.html", b"<b>Atlas</b> forecasts &amp; tides")
    assert document.text == "Atlas forecasts & tides"
    [truncated] = loader.parse("draft.html", b"<b>Atlas</b> <section")
    assert truncated.text == "Atlas <section"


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


def test_json_formatting_preserves_text_within_budget():
    loader = FileLoader(LoaderConfig(max_chars=100))
    original = rb'{"atlas":{"name":"caf\u00e9"}}'
    [document] = loader.parse("atlas.json", original)
    assert '"name": "café"' in document.text
    [padded] = loader.parse("atlas.json", b" " * 150 + original)
    assert padded.text == document.text
    with pytest.raises(ValueError, match="extracted text limit"):
        loader.parse("atlas.json", b'{"atlas":{"notes":[1,2,3,4,5,6,7,8,9,10,11,12]}}')
    larger = b'{"notes":"' + b"a" * 100 + b'"}'
    with pytest.raises(ValueError, match="extracted text limit"):
        loader.parse("atlas.json", larger)


def test_expired_deadline_stops_before_dns(monkeypatch):
    monkeypatch.setattr(ingestion, "URL_TIMEOUT", 0)

    def unexpected_lookup(*args, **kwargs):
        pytest.fail("An expired import must not start a DNS lookup")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_lookup)
    with pytest.raises(ValueError, match="URL ingestion timed out"):
        public_html("https://example.org", LoaderConfig(allow_urls=True))


def test_http_header_reads_share_one_deadline(monkeypatch):
    times = []
    clock = 0.0
    monkeypatch.setattr(ingestion.time, "monotonic", lambda: clock)

    class Stream(io.BytesIO):
        def readinto(self, buffer):
            nonlocal clock
            clock += 1
            data = self.read(1)
            buffer[: len(data)] = data
            return len(data)

    class Socket:
        def makefile(self, *args, **kwargs):
            return Stream(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")

        def settimeout(self, timeout):
            times.append(timeout)

    with ingestion.DeadlineResponse(Socket(), deadline=3) as response:
        with pytest.raises(TimeoutError):
            response.begin()
    assert times == [3, 2, 1]


def test_https_fetch_reads_bounded_html_with_the_pinned_address(monkeypatch):
    body = b"<p>Atlas forecast</p>"
    captured = {}

    class Socket:
        def sendall(self, payload):
            captured["request"] = payload

        def makefile(self, *args, **kwargs):
            headers = (
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: "
                + str(len(body)).encode()
                + b"\r\nConnection: close\r\n\r\n"
            )
            return io.BytesIO(headers + body)

        def settimeout(self, timeout):
            assert timeout > 0

        def close(self):
            pass

    def connect(connection):
        captured["address"] = connection.address
        connection.sock = Socket()

    monkeypatch.setattr(ingestion, "resolve_addresses", lambda host, deadline: {"93.184.215.14"})
    monkeypatch.setattr(ingestion.PinnedHTTPS, "connect", connect)
    loader = FileLoader(LoaderConfig(allow_urls=True, url_hosts=("example.org",)))
    [document] = loader.load_url("https://example.org/atlas?view=full")
    assert captured["address"] == "93.184.215.14"
    assert b"Host: example.org\r\n" in captured["request"]
    assert document.text.strip() == "Atlas forecast"
    assert document.source == "https://example.org/atlas"
