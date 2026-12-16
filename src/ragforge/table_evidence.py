"""Find exact metric and year intersections in indexed text tables."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .models import Chunk, Document

YEAR = r"(?:19|20)\d{2}"
LOOKUP = re.compile(
    r"(?!how many )"
    rf"(?:(?:what|how much) (?:was|were|is|are) )?"
    rf"(?:(?P<entity>[^?\n]{{1,80}}?)['’]s )?(?:the )?"
    rf"(?P<metric>[a-z][a-z0-9 /&()'-]{{0,79}}?) "
    rf"(?:(?:in|for|during) )?(?:the )?(?:(?:fiscal year|fiscal|year) |fy *)?"
    rf"(?P<year>{YEAR})\??",
    re.IGNORECASE,
)
FOLLOW_UP = re.compile(rf"(?:(?:and|what about|how about|in|for) )?({YEAR})\??", re.I)
DATE = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)[ \t]+\d{1,2},"
BETWEEN_YEARS = rf"(?:[ \t|]+|[ \t]*\n(?:[ \t]*{DATE}[ \t]*\n)?[ \t]*)"
HEADER = re.compile(
    rf"^[ \t]*(?:{DATE}[ \t]*\n[ \t]*)?{YEAR}(?:{BETWEEN_YEARS}{YEAR})+[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
UNIT = re.compile(r"(?:^[ \t]*|\([ \t]*)in (thousands|millions|billions)\b", re.I | re.M)
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
VALUE = re.compile(rf"\([ \t]*[$€£]?[ \t]*{NUMBER}[ \t]*\)|[$€£]?[ \t]*[+−-]?{NUMBER}|[—–]")
SEPARATOR = re.compile(r"[ \t|]+")


def metric_lookup(question: str, previous: Iterable[str] = ()) -> re.Match[str] | None:
    query = " ".join(question.split())
    follow_up = FOLLOW_UP.fullmatch(query)
    if follow_up:
        for prior in previous:
            if FOLLOW_UP.fullmatch(prior):
                continue
            lookup = LOOKUP.fullmatch(" ".join(prior.split()))
            if not lookup:
                break
            entity = f"{lookup['entity']}'s " if lookup["entity"] else ""
            return LOOKUP.fullmatch(f"{entity}{lookup['metric']} {follow_up[1]}")
        return None
    return LOOKUP.fullmatch(query)


def find_table_evidence(
    lookup: re.Match[str], documents: Iterable[Document]
) -> tuple[str, Chunk] | None:
    metric, year, entity = lookup["metric"], lookup["year"], lookup["entity"]
    row = re.compile(rf"^[ \t]*{re.escape(metric)}:?(?=[ \t|])", re.IGNORECASE | re.MULTILINE)
    entity_word = (
        re.compile(rf"(?<!\w){re.escape(entity)}(?!\w)", re.IGNORECASE) if entity else None
    )
    answer: tuple[str, Chunk] | None = None
    observed = ""
    unit = ""
    currency = ""
    best_detail = -1
    for doc in documents:
        if entity_word and not entity_word.search(f"{doc.source}\n{doc.text[:500]}"):
            continue
        for match in row.finditer(doc.text):
            tail = doc.text[match.end() : match.end() + 301].split("\n", 1)[0]
            if len(tail) > 300:
                continue
            cells = read_cells(tail.strip(" \t|"))
            if not cells:
                continue
            start = max(0, match.start() - 1800)
            headers = list(HEADER.finditer(doc.text, start, match.start()))
            if not headers:
                continue
            header = headers[-1]
            years = re.findall(YEAR, header.group())
            if year not in years or len(set(years)) != len(years) or len(years) != len(cells):
                continue
            value = re.sub(r"\s+", "", cells[years.index(year)])
            if value in {"—", "–"}:
                continue
            symbols = set(re.findall(r"[$€£]", tail))
            if len(symbols) == 1 and not any(symbol in value for symbol in symbols):
                symbol = next(iter(symbols))
                value = "(" + symbol + value[1:] if value.startswith("(") else symbol + value
            next_currency = next(iter(re.findall(r"[$€£]", value)), "")
            amount = re.sub(r"[$€£,+]", "", value).replace("−", "-")
            if amount.startswith("("):
                amount = "-" + amount[1:-1]

            context_start = max(start, header.start() - 240)
            units = list(UNIT.finditer(doc.text, context_start, header.start()))
            next_unit = ""
            excerpt_start = header.start()
            if units and "%" not in value and "per share" not in metric.casefold():
                reference = units[-1]
                next_unit = {"thousands": "thousand", "millions": "million", "billions": "billion"}[
                    reference[1].lower()
                ]
                excerpt_start = reference.start()

            if (
                (observed and amount != observed)
                or (unit and next_unit and unit != next_unit)
                or (currency and next_currency and currency != next_currency)
            ):
                return None
            observed = amount
            unit = unit or next_unit
            currency = currency or next_currency
            detail = bool(next_unit) + bool(next_currency)
            if detail > best_detail:
                best_detail = detail
                shown = f"{value} {next_unit}" if next_unit else value
                answer = (
                    f"{metric[0].upper() + metric[1:]} in {year} was {shown}.",
                    Chunk.span(doc, excerpt_start, match.end() + len(tail)),
                )
    return answer


def read_cells(text: str) -> list[str]:
    cells = []
    position = 0
    while position < len(text):
        value = VALUE.match(text, position)
        if not value:
            return []
        cells.append(value.group())
        if value.end() == len(text):
            return cells
        separator = SEPARATOR.match(text, value.end())
        if not separator:
            return []
        position = separator.end()
    return cells
