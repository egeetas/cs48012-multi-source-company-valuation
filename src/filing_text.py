"""
Annual Filing Text
==================
Deterministic tools for the full text of a company's 10-K (zero tokens).

  - load_annual_report: find the 10-K that matches the XBRL period, fetch it
    from SEC EDGAR Archives and cache the parsed text under data/filings/
  - FilingDocument: section outline, paragraph search and paragraph reads

The anomaly investigator reads filings only through these functions, so every
passage it cites has a paragraph ID that the evidence gate can check.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import httpx

from .edgar_client import CACHE_DIR, EDGAR_HEADERS

ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
FILING_CACHE_DIR = CACHE_DIR / "filings"

_BLOCK_TAGS = {"p", "div", "tr", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section"}
_HIDDEN_TAGS = {"script", "style", "ix:header"}
_SECTION_HEADING = re.compile(r"^(item\s+\d{1,2}[a-c]?\.|note\s+\d{1,2}\.)\s*(.*)$", re.IGNORECASE)
_MAX_TITLE_CHARS = 150
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "by", "with", "as", "at", "from",
    "is", "was", "were", "be", "been", "are", "our", "we", "its", "it", "this", "that", "which",
}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in _HIDDEN_TAGS:
            self._hidden += 1
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in _HIDDEN_TAGS:
            self._hidden = max(0, self._hidden - 1)
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._hidden:
            self.parts.append(data)


def html_to_lines(html: str) -> list[str]:
    """Convert filing HTML (including inline XBRL) to non-empty text lines."""
    extractor = _TextExtractor()
    extractor.feed(html)
    text = "".join(extractor.parts).replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return [line for line in lines if line and set(line) - {"|", " "}]


def _heading_label(raw: str) -> str:
    word, number = raw.split(None, 1)
    return f"{word.capitalize()} {number.upper()}"


def split_sections(lines: list[str]) -> list[dict]:
    """Group lines into Item and Note sections.

    Handles headings in upper or title case, titles on the next line ("Item 7." then
    "Management's Discussion ..."), and page headers that repeat the current heading
    ("ITEM 1. Business (Continued)"). A bare label with no title line after it, as in a
    table of contents, stays a paragraph."""
    sections = [{"name": "Cover Page", "paragraphs": []}]
    current_label = None
    index = 0
    while index < len(lines):
        line = lines[index]
        match = _SECTION_HEADING.match(line)
        if match:
            label, title = _heading_label(re.sub(r"\s+", " ", match.group(1))), match.group(2).strip()
            if not title:
                following = lines[index + 1] if index + 1 < len(lines) else ""
                if following and len(following) <= _MAX_TITLE_CHARS and not _SECTION_HEADING.match(following):
                    title = following
                    index += 1
            if title:
                if label != current_label:  # a repeated label is a page header, not a new section
                    current_label = label
                    sections.append({"name": f"{label} {title}", "paragraphs": []})
                index += 1
                continue
        sections[-1]["paragraphs"].append(line)
        index += 1
    return [section for section in sections if section["paragraphs"]]


def _terms(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


def normalize_quote_text(text: str) -> str:
    """Normalize typography and whitespace so quotes can be matched exactly."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class FilingDocument:
    """A parsed annual filing with stable paragraph IDs (P0001, P0002, ...)."""
    ticker: str
    cik: str
    accession: str
    form: str
    period_end: str
    url: str
    sections: list[dict]
    _paragraphs: dict[str, dict] = field(default_factory=dict, init=False, repr=False)
    _idf: dict[str, float] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        counter = 0
        document_frequency: Counter = Counter()
        for section_index, section in enumerate(self.sections):
            section["ids"] = []
            for text in section["paragraphs"]:
                counter += 1
                pid = f"P{counter:04d}"
                terms = _terms(text)
                self._paragraphs[pid] = {"id": pid, "section": section["name"], "section_index": section_index,
                                         "text": text, "terms": Counter(terms)}
                section["ids"].append(pid)
                document_frequency.update(set(terms))
        total = max(counter, 1)
        self._idf = {term: math.log(1 + total / count) for term, count in document_frequency.items()}

    @property
    def metadata(self) -> dict:
        return {"ticker": self.ticker, "cik": self.cik, "accession": self.accession,
                "form": self.form, "period_end": self.period_end, "url": self.url}

    def outline(self) -> list[dict]:
        return [{"section": s["name"], "paragraphs": len(s["ids"]), "first_id": s["ids"][0]}
                for s in self.sections]

    def paragraph(self, pid: str) -> dict | None:
        entry = self._paragraphs.get(pid)
        return None if entry is None else {"id": pid, "section": entry["section"], "text": entry["text"]}

    def search(self, query: str, limit: int = 5, section: str = "") -> list[dict]:
        """Rank paragraphs by matched query terms (IDF-weighted), favoring longer prose over table cells."""
        query_terms = set(_terms(query))
        if not query_terms:
            return []
        scored = []
        for pid, entry in self._paragraphs.items():
            if section and section.lower() not in entry["section"].lower():
                continue
            matched = query_terms & entry["terms"].keys()
            if not matched:
                continue
            score = sum(self._idf.get(term, 0) for term in matched)
            score *= 1 + 0.1 * min(len(entry["text"]) / 200, 3)
            scored.append((score, pid))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.paragraph(pid) for _, pid in scored[:limit]]

    def read(self, start_id: str, count: int = 5) -> list[dict]:
        """Read consecutive paragraphs within the section that contains start_id."""
        entry = self._paragraphs.get(start_id)
        if entry is None:
            return []
        ids = self.sections[entry["section_index"]]["ids"]
        index = ids.index(start_id)
        return [self.paragraph(pid) for pid in ids[index:index + max(1, min(count, 10))]]

    def to_cache(self) -> dict:
        return {**self.metadata, "sections": [{"name": s["name"], "paragraphs": s["paragraphs"]}
                                              for s in self.sections]}

    @classmethod
    def from_cache(cls, data: dict) -> "FilingDocument":
        return cls(ticker=data["ticker"], cik=data["cik"], accession=data["accession"], form=data["form"],
                   period_end=data["period_end"], url=data["url"],
                   sections=[{"name": s["name"], "paragraphs": list(s["paragraphs"])} for s in data["sections"]])


def find_annual_filing(submissions: dict, period_end: str) -> dict | None:
    """Return the 10-K whose report date matches the XBRL period end."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    for index, form in enumerate(forms):
        if form == "10-K" and recent.get("reportDate", [""] * len(forms))[index] == period_end:
            return {
                "accession": recent["accessionNumber"][index],
                "document": recent["primaryDocument"][index],
                "period_end": period_end,
            }
    return None


def _cache_path(ticker: str, accession: str) -> Path:
    return FILING_CACHE_DIR / f"{ticker.lower()}_{accession}.json"


def load_annual_report(raw_edgar_data: dict, financials: dict, *, demo_mode: bool,
                       http_client: httpx.Client | None = None) -> tuple[FilingDocument | None, str]:
    """Load the 10-K for the XBRL period. Returns (document, status message)."""
    ticker = financials.get("ticker") or raw_edgar_data.get("ticker", "")
    cik = financials.get("cik") or raw_edgar_data.get("cik", "")
    period_end = financials.get("period_end", "")
    filing = find_annual_filing(raw_edgar_data.get("submissions", {}), period_end)
    if not filing or not cik:
        return None, f"No 10-K matching fiscal period {period_end or 'unknown'} in the SEC submissions list."

    path = _cache_path(ticker, filing["accession"])
    if path.exists():
        return FilingDocument.from_cache(json.loads(path.read_text(encoding="utf-8"))), f"Loaded cached 10-K {filing['accession']}."
    if demo_mode:
        return None, f"10-K {filing['accession']} is not cached. Run live mode once to fetch it."

    url = ARCHIVE_URL.format(cik=int(cik), accession=filing["accession"].replace("-", ""),
                             document=filing["document"])
    owns_client = http_client is None
    client = http_client or httpx.Client(headers={**EDGAR_HEADERS, "Accept": "text/html"},
                                         timeout=60.0, follow_redirects=True)
    try:
        response = client.get(url)
        response.raise_for_status()
        html = response.text
    except httpx.HTTPError as error:
        return None, f"Could not fetch 10-K {filing['accession']}: {type(error).__name__}."
    finally:
        if owns_client:
            client.close()

    sections = split_sections(html_to_lines(html))
    if not sections:
        return None, f"10-K {filing['accession']} contained no readable text."
    document = FilingDocument(ticker=ticker, cik=cik, accession=filing["accession"], form="10-K",
                              period_end=period_end, url=url, sections=sections)
    FILING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document.to_cache(), ensure_ascii=False), encoding="utf-8")
    return document, f"Fetched 10-K {filing['accession']} from SEC EDGAR."
