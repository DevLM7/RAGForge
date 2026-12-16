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
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as ResolverTimeout
from functools import partial
from html import unescape
from html.parser import HTMLParser
from itertools import repeat
from pathlib import Path
from threading import BoundedSemaphore, Thread
from typing import cast
from urllib.parse import urlsplit
from zipfile import ZipFile

from typing_extensions import Buffer

from .config import LoaderConfig
from .models import Document, Scalar

FORMATS = {".pdf", ".txt", ".md", ".markdown", ".csv", ".json", ".docx", ".html", ".htm"}
URL_TIMEOUT = 15.0
SOCKET_TIMEOUT = 5.0
DNS_WORKERS = 4
MAX_DOCX_CELLS = 50_000
dns_slots = BoundedSemaphore(DNS_WORKERS)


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


def remaining_time(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def resolve_addresses(host: str, deadline: float) -> set[str]:
    remaining_time(deadline)
    # The OS resolver may outlive a timed-out request. Bound those outstanding calls.
    if not dns_slots.acquire(blocking=False):
        raise ValueError("URL resolution is busy; try again")
    lookup: Future[set[str]] = Future()

    def resolve() -> None:
        try:
            records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            lookup.set_result({str(record[4][0]) for record in records})
        except Exception as error:
            lookup.set_exception(error)
        finally:
            dns_slots.release()

    try:
        Thread(target=resolve, name="ragforge-dns", daemon=True).start()
    except Exception:
        dns_slots.release()
        raise
    try:
        return lookup.result(timeout=remaining_time(deadline))
    except ResolverTimeout as error:
        raise TimeoutError from error


class DeadlineReader(io.RawIOBase):
    """Refresh the deadline for each actual socket read, including buffered header reads."""

    def __init__(self, sock: socket.socket, deadline: float):
        self.sock = sock
        self.deadline = deadline
        self.stream = cast(io.RawIOBase, sock.makefile("rb", buffering=0))

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer) -> int | None:
        self.sock.settimeout(min(SOCKET_TIMEOUT, remaining_time(self.deadline)))
        return self.stream.readinto(buffer)

    def close(self) -> None:
        if hasattr(self, "stream"):
            self.stream.close()
        super().close()


class DeadlineResponse(http.client.HTTPResponse):
    def __init__(
        self,
        sock: socket.socket,
        debuglevel: int = 0,
        method: str | None = None,
        *,
        deadline: float,
    ):
        super().__init__(sock, debuglevel, method=method)
        self.fp.close()
        self.fp = io.BufferedReader(DeadlineReader(sock, deadline))


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, address: str, deadline: float):
        self.tls_context = ssl.create_default_context()
        super().__init__(host, 443, timeout=SOCKET_TIMEOUT, context=self.tls_context)
        self.address = address
        self.deadline = deadline
        # http.client calls response_class as a factory with the connected socket.
        self.response_class = partial(DeadlineResponse, deadline=deadline)  # type: ignore[assignment]

    def connect(self) -> None:
        family = socket.AF_INET6 if ":" in self.address else socket.AF_INET
        raw = socket.socket(family, socket.SOCK_STREAM)
        try:
            raw.settimeout(min(SOCKET_TIMEOUT, remaining_time(self.deadline)))
            raw.connect((self.address, 443))
            raw.settimeout(min(SOCKET_TIMEOUT, remaining_time(self.deadline)))
            self.sock = self.tls_context.wrap_socket(raw, server_hostname=self.host)
            self.sock.settimeout(min(SOCKET_TIMEOUT, remaining_time(self.deadline)))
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
    deadline = time.monotonic() + URL_TIMEOUT
    connection = None
    try:
        addresses = resolve_addresses(host, deadline)
        parsed = [ipaddress.ip_address(address) for address in addresses]
        if not parsed or any(
            not addr.is_global or addr.is_multicast or addr.is_reserved for addr in parsed
        ):
            raise ValueError("URL must resolve exclusively to public unicast addresses")
        connection = PinnedHTTPS(host, min(addresses), deadline)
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
                block = response.read1(min(65536, config.max_bytes + 1 - len(output)))
                remaining_time(deadline)
                if not block:
                    return bytes(output)
                output.extend(block)
        raise ValueError("web page exceeds the byte limit")
    except TimeoutError as error:
        raise ValueError("URL ingestion timed out") from error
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
            return self.load_url(source)
        path = Path(source)
        if not path.is_file() or path.is_symlink():
            raise ValueError("source must be a regular file")
        with path.open("rb") as stream:
            body = stream.read(self.config.max_bytes + 1)
        return self.parse(str(path.resolve()), body, metadata={"filename": path.name})

    def load_url(self, source: str) -> list[Document]:
        body = public_html(source, self.config)
        # A URL query can contain private data, so omit it from citation metadata.
        target = urlsplit(source)
        label = target._replace(query="", fragment="").geturl()
        return self.parse(label, body, suffix=".html", metadata={"source_url": label})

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
                    # Keep unfinished markup as text instead of rescanning it at EOF.
                    parser.handle_data(unescape(parser.rawdata))
                    text = "".join(parser.parts)
                elif suffix == ".json":
                    value = json.loads(text)
                    formatted = io.StringIO()
                    remaining = cfg.max_chars
                    for block in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(value):
                        remaining -= len(block)
                        if remaining < 0:
                            raise ValueError("document exceeds the extracted text limit")
                        formatted.write(block)
                    text = formatted.getvalue()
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
        if reader.is_encrypted:
            raise ValueError("This PDF is encrypted. Upload an unencrypted copy.")
        page_count = len(reader.pages)
        if page_count > self.config.max_pages:
            raise ValueError(
                f"PDF has {page_count} pages. This workspace's PDF page limit is "
                f"{self.config.max_pages}."
            )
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
        from docx.table import _Cell

        with ZipFile(io.BytesIO(body)) as archive:
            entries = archive.infolist()
            if len(entries) > 1000 or sum(entry.file_size for entry in entries) > min(
                16 * self.config.max_bytes, 64 * 1024**2
            ):
                raise ValueError("DOCX archive expands beyond the parser limit")
        doc = WordDocument(io.BytesIO(body))

        def lines() -> Iterator[Iterable[str]]:
            yield from ((paragraph.text,) for paragraph in doc.paragraphs)
            remaining_cells = MAX_DOCX_CELLS
            for table in doc.tables:
                previous: dict[int, tuple[int, str]] = {}
                for row in table.rows:
                    column = row._tr.grid_before
                    merged: dict[int, tuple[int, str]] = {}
                    values: list[str] = []
                    # Resolve vertical continuation from the prior row without rescanning it.
                    for cell in row._tr.tc_lst:
                        span = cell.grid_span
                        if span < 1 or span > remaining_cells:
                            raise ValueError("DOCX table exceeds the cell limit")
                        remaining_cells -= span
                        if cell.vMerge == "continue":
                            above = previous.get(column)
                            if above is None or above[0] != span:
                                raise ValueError("invalid DOCX vertical merge")
                            text = above[1]
                        else:
                            text = _Cell(cell, table).text
                        if cell.vMerge is not None:
                            merged[column] = (span, text)
                        values.extend(repeat(text, span))
                        column += span
                    previous = merged
                    yield values

        output = io.StringIO()
        remaining = self.config.max_chars
        for line_index, line in enumerate(lines()):
            if line_index:
                remaining -= 1
                if remaining < 0:
                    raise ValueError("document exceeds the extracted text limit")
                output.write("\n")
            for cell_index, text in enumerate(line):
                separator = " | " if cell_index else ""
                remaining -= len(separator) + len(text)
                if remaining < 0:
                    raise ValueError("document exceeds the extracted text limit")
                output.write(separator)
                output.write(text)
        return output.getvalue()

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
