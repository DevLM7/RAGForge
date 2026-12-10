"""Bounded file parsers and opt-in HTTPS ingestion."""

from __future__ import annotations

import csv
import http.client
import io
import ipaddress
import json
import re
import socket
import ssl
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from .config import LoaderConfig
from .models import Document, Scalar

FORMATS = {".pdf", ".txt", ".md", ".markdown", ".csv", ".json", ".docx", ".html", ".htm"}


class TextHTML(HTMLParser):
    blocks = {"p", "div", "br", "li", "td", "h1", "h2", "h3", "section", "article"}
    hidden = {"script", "style", "head", "template", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.hidden:
            self.skip.append(tag)
        elif not self.skip and tag in self.blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skip and self.skip[-1] == tag:
            self.skip.pop()
        elif not self.skip and tag in self.blocks:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, address: str):
        self.tls_context = ssl.create_default_context()
        super().__init__(host, 443, timeout=5, context=self.tls_context)
        self.address = address

    def connect(self) -> None:
        raw = socket.create_connection((self.address, 443), timeout=self.timeout)
        try:
            self.sock = self.tls_context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def public_html(url: str, config: LoaderConfig) -> bytes:
    if not config.allow_urls:
        raise ValueError("URL ingestion is disabled")
    if len(url) > 2048 or any(ord(char) <= 32 for char in url) or "\\" in url:
        raise ValueError("invalid URL")
    target = urlsplit(url)
    host = target.hostname or ""
    if (
        target.scheme != "https"
        or target.port not in (None, 443)
        or target.username is not None
        or target.password is not None
        or not re.fullmatch(r"[a-z0-9.-]+", host)
        or "." not in host
    ):
        raise ValueError("provide a public HTTPS hostname on port 443")
    if config.url_hosts and host not in config.url_hosts:
        raise ValueError("URL hostname is outside the allowlist")
    connection = None
    try:
        addresses = {
            str(record[4][0]) for record in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        }
        parsed = [ipaddress.ip_address(address) for address in addresses]
        if not parsed or any(
            not addr.is_global or addr.is_multicast or addr.is_reserved for addr in parsed
        ):
            raise ValueError("URL must resolve exclusively to public unicast addresses")
        connection = PinnedHTTPS(host, sorted(addresses)[0])
        deadline = time.monotonic() + 15
        connection.request(
            "GET",
            (target.path or "/") + ("?" + target.query if target.query else ""),
            headers={"Accept": "text/html", "Accept-Encoding": "identity"},
        )
        with connection.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "text/html":
                raise ValueError("URL must return HTML directly with HTTP 200")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("compressed web responses are disabled")
            output = bytearray()
            while len(output) <= config.max_bytes:
                if time.monotonic() >= deadline:
                    raise ValueError("URL ingestion timed out")
                block = response.read1(min(65536, config.max_bytes + 1 - len(output)))
                if not block:
                    return bytes(output)
                output.extend(block)
        raise ValueError("web page exceeds the byte limit")
    except (OSError, http.client.HTTPException) as error:
        raise ValueError("could not fetch public URL") from error
    finally:
        if connection is not None:
            connection.close()


class FileLoader:
    def __init__(self, config: LoaderConfig):
        self.config = config

    def load(self, source: str) -> list[Document]:
        if source.lower().startswith(("http://", "https://")):
            body = public_html(source, self.config)
            # A URL query can contain private data, so omit it from citation metadata.
            target = urlsplit(source)
            label = target._replace(query="", fragment="").geturl()
            return self.parse(label, body, suffix=".html", metadata={"source_url": label})
        path = Path(source)
        if not path.is_file() or path.is_symlink():
            raise ValueError("source must be a regular file")
        with path.open("rb") as stream:
            body = stream.read(self.config.max_bytes + 1)
        return self.parse(str(path.resolve()), body, metadata={"filename": path.name})

    def parse(
        self,
        source: str,
        body: bytes,
        *,
        suffix: str | None = None,
        metadata: dict[str, Scalar] | None = None,
    ) -> list[Document]:
        suffix = suffix or Path(source).suffix.lower()
        cfg = self.config
        if suffix not in FORMATS:
            raise ValueError(f"unsupported format: {suffix or '(none)'}")
        if len(body) > cfg.max_bytes:
            raise ValueError("file exceeds the byte limit")
        extras: dict[str, Scalar] = {"format": suffix[1:], **(metadata or {})}
        try:
            if suffix == ".pdf":
                pages = self._pdf(body)
            elif suffix == ".docx":
                pages = [(None, self._docx(body))]
            else:
                text = body.decode("utf-8-sig")
                if "\0" in text:
                    raise ValueError("binary data in text input")
                if suffix in {".html", ".htm"}:
                    parser = TextHTML()
                    parser.feed(text)
                    parser.close()
                    text = "".join(parser.parts)
                elif suffix == ".json":
                    text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                elif suffix == ".csv":
                    text = "\n".join(
                        " | ".join(row) for row in csv.reader(io.StringIO(text), strict=True)
                    )
                pages = [(None, text)]
        except ImportError as error:
            raise ValueError(
                "install ragforge-toolkit[parsers] or [ocr] for this format"
            ) from error
        except Exception as error:
            if isinstance(error, ValueError) and type(error) is ValueError:
                raise
            raise ValueError(f"could not parse {suffix[1:]} document") from error
        docs = [
            Document(text=text, source=source, page=page, metadata=extras)
            for page, text in pages
            if text.strip()
        ]
        if not docs:
            raise ValueError("document has no extractable text")
        if sum(len(doc.text) for doc in docs) > cfg.max_chars:
            raise ValueError("document exceeds the extracted text limit")
        return docs

    def _pdf(self, body: bytes) -> list[tuple[int | None, str]]:
        from pypdf import PdfReader

        if not body.startswith(b"%PDF-"):
            raise ValueError("invalid PDF signature")
        reader = PdfReader(io.BytesIO(body))
        if reader.is_encrypted or len(reader.pages) > self.config.max_pages:
            raise ValueError("encrypted PDF or PDF page limit exceeded")
        pages: list[tuple[int | None, str]] = []
        remaining = self.config.max_chars
        for index, page in enumerate(reader.pages, 1):
            content = page.get_contents()
            if content is not None and len(content.get_data()) > 8 * self.config.max_bytes:
                raise ValueError("PDF page content exceeds the decoded size limit")
            text = page.extract_text() or ""
            if not text.strip() and self.config.ocr:
                text = self._ocr(body, index - 1)
            remaining -= len(text)
            if remaining < 0:
                raise ValueError("document exceeds the extracted text limit")
            pages.append((index, text))
        return pages

    def _docx(self, body: bytes) -> str:
        from docx import Document as WordDocument

        with ZipFile(io.BytesIO(body)) as archive:
            entries = archive.infolist()
            if len(entries) > 1000 or sum(entry.file_size for entry in entries) > min(
                16 * self.config.max_bytes, 64 * 1024**2
            ):
                raise ValueError("DOCX archive expands beyond the parser limit")
        doc = WordDocument(io.BytesIO(body))
        lines = [p.text for p in doc.paragraphs]
        lines.extend(
            " | ".join(cell.text for cell in row.cells)
            for table in doc.tables
            for row in table.rows
        )
        return "\n".join(lines)

    @staticmethod
    def _ocr(body: bytes, page_number: int) -> str:
        import pypdfium2
        import pytesseract

        with pypdfium2.PdfDocument(body) as pdf:
            page = pdf[page_number]
            try:
                width, height = page.get_size()
                if width <= 0 or height <= 0:
                    raise ValueError("invalid OCR page dimensions")
                scale = min(2.0, 2000 / max(width, height))
                bitmap = page.render(scale=scale)
                try:
                    return str(pytesseract.image_to_string(bitmap.to_pil(), timeout=12))
                finally:
                    bitmap.close()
            finally:
                page.close()
