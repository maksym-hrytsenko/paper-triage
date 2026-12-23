"""Parse arXiv OAI-PMH `ListRecords` pages (metadataPrefix=arXiv) into flat records.

Only fields needed for the model are kept. Author names, comments and journal
references are dropped on purpose: the project stores no personal data. E-mail
addresses that sometimes appear inside abstracts are masked.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "arxiv": "http://arxiv.org/OAI/arXiv/",
}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class Page:
    records: list[dict[str, object]]
    resumption_token: str | None
    complete_list_size: int | None
    deleted: int


class OAIError(RuntimeError):
    """An OAI-PMH protocol error such as badResumptionToken."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def clean_text(text: str) -> str:
    """Collapse whitespace and mask e-mail addresses."""
    return EMAIL.sub("[email]", SPACES.sub(" ", text)).strip()


def _text(node: ET.Element | None, path: str) -> str | None:
    if node is None:
        return None
    found = node.find(path, NS)
    if found is None or found.text is None:
        return None
    return found.text


def parse_page(xml: bytes | str) -> Page:
    root = ET.fromstring(xml)
    error = root.find("oai:error", NS)
    if error is not None:
        code = error.get("code", "unknown")
        if code == "noRecordsMatch":
            return Page(records=[], resumption_token=None, complete_list_size=0, deleted=0)
        raise OAIError(code, (error.text or "").strip())

    records: list[dict[str, object]] = []
    deleted = 0
    for rec in root.iterfind("oai:ListRecords/oai:record", NS):
        header = rec.find("oai:header", NS)
        if header is not None and header.get("status") == "deleted":
            deleted += 1
            continue
        meta = rec.find("oai:metadata/arxiv:arXiv", NS)
        paper_id = _text(meta, "arxiv:id")
        abstract = _text(meta, "arxiv:abstract")
        categories = (_text(meta, "arxiv:categories") or "").split()
        if not paper_id or not abstract or not categories:
            continue
        records.append(
            {
                "paper_id": paper_id,
                "datestamp": _text(header, "oai:datestamp"),
                "created": _text(meta, "arxiv:created"),
                "updated": _text(meta, "arxiv:updated"),
                "title": clean_text(_text(meta, "arxiv:title") or ""),
                "abstract": clean_text(abstract),
                # In the arXiv format the primary category is listed first.
                "primary_category": categories[0],
                "categories": " ".join(categories),
                "license": _text(meta, "arxiv:license"),
            }
        )

    token_node = root.find("oai:ListRecords/oai:resumptionToken", NS)
    token = None
    size = None
    if token_node is not None:
        token = (token_node.text or "").strip() or None
        raw_size = token_node.get("completeListSize")
        size = int(raw_size) if raw_size and raw_size.isdigit() else None
    return Page(records=records, resumption_token=token, complete_list_size=size, deleted=deleted)
