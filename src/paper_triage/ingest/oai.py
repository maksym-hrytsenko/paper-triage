"""Polite, resumable OAI-PMH harvester for arXiv metadata.

Raw zone layout (immutable, append-only):

    data/raw/oai/<harvest_id>/page-00001.xml.gz   original responses
    data/raw/oai/state.json                       checkpoint and high-water mark

Interim zone: one Parquet file per page in data/interim/papers/.
If a harvest is interrupted, the next call continues from the saved
resumption token; when the token has expired, it restarts from the same
`from` date (duplicates are removed later, when the dataset is built).
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import pandas as pd

from paper_triage.config import Config
from paper_triage.data.schema import validate_papers
from paper_triage.ingest.parse import OAIError, Page, parse_page

log = logging.getLogger(__name__)


@dataclass
class HarvestResult:
    harvest_id: str
    pages: int
    records: int
    deleted: int
    from_date: str
    max_datestamp: str | None
    complete: bool


class PoliteClient:
    """One connection, a minimum pause between requests, Retry-After honoured."""

    def __init__(
        self,
        min_interval_s: float,
        timeout_s: float,
        max_retries: int,
        user_agent: str,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = httpx.Client(
            timeout=timeout_s,
            headers={"User-Agent": user_agent},
            transport=transport,
            limits=httpx.Limits(max_connections=1),
            follow_redirects=True,
        )
        self._min_interval = min_interval_s
        self._max_retries = max_retries
        self._sleep = sleep
        self._last = 0.0

    def get(self, url: str, params: dict[str, str]) -> bytes:
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self._client.get(url, params=params)
            except httpx.TransportError as exc:
                log.warning("request failed (%s), attempt %d", exc, attempt + 1)
                self._sleep(min(60.0, 5.0 * 2**attempt))
                continue
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 5.0 * 2**attempt
                log.warning("HTTP %d, retrying in %.0f s", resp.status_code, delay)
                self._sleep(min(delay, 300.0))
                continue
            resp.raise_for_status()
        raise RuntimeError(f"giving up after {self._max_retries + 1} attempts: {url}")

    def close(self) -> None:
        self._client.close()


class Harvester:
    def __init__(self, cfg: Config, client: PoliteClient | None = None) -> None:
        self.cfg = cfg
        ic = cfg.ingest
        self.client = client or PoliteClient(
            ic.min_interval_s, ic.timeout_s, ic.max_retries, ic.user_agent
        )
        self.raw_root = cfg.raw_dir / "oai"
        self.interim = cfg.interim_dir / "papers"
        self.state_path = self.raw_root / "state.json"

    # -- state ---------------------------------------------------------------
    def load_state(self) -> dict[str, object]:
        if self.state_path.exists():
            data: dict[str, object] = json.loads(self.state_path.read_text())
            return data
        return {"last_datestamp": None, "in_progress": None}

    def save_state(self, state: dict[str, object]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.state_path)  # atomic: a crash never leaves half a file

    # -- harvesting ----------------------------------------------------------
    def _store_page(self, harvest_id: str, number: int, raw: bytes, page: Page) -> None:
        folder = self.raw_root / harvest_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"page-{number:05d}.xml.gz").write_bytes(gzip.compress(raw))
        if not page.records:
            return
        frame = validate_papers(pd.DataFrame(page.records))
        frame["harvest_id"] = harvest_id
        self.interim.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(self.interim / f"{harvest_id}-{number:05d}.parquet", index=False)

    def run(self, max_pages: int | None = None) -> HarvestResult:
        ic = self.cfg.ingest
        state = self.load_state()
        progress = state.get("in_progress")
        if isinstance(progress, dict):
            harvest_id = str(progress["harvest_id"])
            from_date = str(progress["from_date"])
            token: str | None = progress.get("token")  # type: ignore[assignment]
            page_no = int(progress["pages"])
            max_ds: str | None = progress.get("max_datestamp")  # type: ignore[assignment]
            log.info("resuming harvest %s after page %d", harvest_id, page_no)
        else:
            harvest_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            last = state.get("last_datestamp")
            from_date = str(last) if last else ic.start_date
            token, page_no, max_ds = None, 0, None
            log.info("new harvest %s from %s", harvest_id, from_date)

        records = deleted = fetched = 0
        limit = max_pages if max_pages is not None else ic.max_pages
        complete = False
        while limit is None or fetched < limit:
            if token:
                params = {"verb": "ListRecords", "resumptionToken": token}
            else:
                params = {
                    "verb": "ListRecords",
                    "metadataPrefix": ic.metadata_prefix,
                    "set": ic.set_spec,
                    "from": from_date,
                }
            raw = self.client.get(ic.base_url, params)
            try:
                page = parse_page(raw)
            except OAIError as exc:
                if exc.code == "badResumptionToken":
                    log.warning("resumption token expired; restarting from %s", from_date)
                    token = None
                    continue
                raise
            page_no += 1
            fetched += 1
            self._store_page(harvest_id, page_no, raw, page)
            records += len(page.records)
            deleted += page.deleted
            stamps = [str(r["datestamp"]) for r in page.records if r.get("datestamp")]
            if stamps:
                top = max(stamps)
                max_ds = top if max_ds is None or top > max_ds else max_ds
            token = page.resumption_token
            log.info(
                "page %d: %d records (list size %s)",
                page_no,
                len(page.records),
                page.complete_list_size,
            )
            if not token:
                complete = True
                break
            state["in_progress"] = {
                "harvest_id": harvest_id,
                "from_date": from_date,
                "token": token,
                "pages": page_no,
                "max_datestamp": max_ds,
            }
            self.save_state(state)

        if complete:
            state["in_progress"] = None
            if max_ds:
                state["last_datestamp"] = max_ds
            history = state.setdefault("history", [])
            if isinstance(history, list):
                history.append(
                    {
                        "harvest_id": harvest_id,
                        "from": from_date,
                        "pages": page_no,
                        "max_datestamp": max_ds,
                    }
                )
            self.save_state(state)
        return HarvestResult(harvest_id, page_no, records, deleted, from_date, max_ds, complete)
