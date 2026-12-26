import json
import time
from datetime import datetime, timezone
import gspread
from gspread.exceptions import APIError
from google.oauth2.service_account import Credentials
import requests

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

DEFAULT_EXCLUDES_SEED = [
    "lot",
    "reprint",
    "rp",
    "digital",
    "bunt",
    "pick your",
    "you pick",
    "complete your set",
    "mystery",
    "repack",
    "hot pack",
    "break",
    "empty box",
    "proxy",
    "custom card",
    "aceo",
]

HEADERS = {
    "Watchlist": [
        "query",
        "max_buy",
        "required_tokens",
        "required_regex",
        "excludes",
        "tax_rate",
        "ai_criteria",
        "category_id",
        "market_value",
        "bin_every_min",
    ],
    "Excludes": ["keyword"],
    "Shortlist": [
        "item_id",
        "end_time",
        "title",
        "matched_row",
        "max_buy",
        "tax_rate",
        "item_url",
        "image_url",
        "alert_stage",
        "market_value",
        "value_source",
        "ml_priority",
    ],
    "Seen_Items": ["item_id", "status", "expires_at"],
    "Dry_Run": [
        "timestamp",
        "stage",
        "end_time",
        "title",
        "next_bid",
        "shipping",
        "ship_est",
        "tax",
        "total",
        "max_buy",
        "flag",
        "item_url",
    ],
    "ML_Feedback": [
        "ts",
        "item_id",
        "matched_row",
        "channel",
        "title",
        "price",
        "max_buy",
        "ml_p_good",
        "ml_decision",
        "ai_verdict",
        "label",
        "source",
        "weight",
        "manual_override",
        "reason",
    ],
    "Meta": ["key", "value"],
    "Market": ["row_key", "median_ask", "count", "checked_at"],
}


def parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def safe_int(val, default: int = 0) -> int:
    if val in (None, ""):
        return default
    try:
        return int(str(val).strip())
    except ValueError:
        return default


def _col_letter(n: int) -> str:
    result = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _with_sheets_retry(fn, max_attempts: int = 3):
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except APIError as exc:
            code = getattr(exc.response, "status_code", None)
            if code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                time.sleep(2 ** attempt)
                continue
            raise
        except requests.RequestException:
            if attempt < max_attempts:
                time.sleep(2 ** attempt)
                continue
            raise


def _read_rows(ws) -> tuple[list[tuple[int, dict[str, str]]], int]:
    """Read a worksheet via get_all_values; tolerates blank/extra/duplicate headers."""
    values = _with_sheets_retry(ws.get_all_values)
    if not values:
        return [], 0
    headers = [str(h).strip() for h in values[0]]
    rows: list[tuple[int, dict[str, str]]] = []
    for row_num, raw in enumerate(values[1:], start=2):
        record: dict[str, str] = {}
        for i, h in enumerate(headers):
            if h and h not in record:
                record[h] = str(raw[i]) if i < len(raw) else ""
        rows.append((row_num, record))
    return rows, len(values)


class SheetsState:
    def __init__(self, sheet_id: str, service_account_json: str):
        creds_info = json.loads(service_account_json)
        creds = Credentials.from_service_account_info(creds_info, scopes=SCOPES)
        client = gspread.authorize(creds)
        self.book = _with_sheets_retry(lambda: client.open_by_key(sheet_id))

        existing = {ws.title: ws for ws in _with_sheets_retry(self.book.worksheets)}
        self.tabs = {}
        for name, cols in HEADERS.items():
            if name in existing:
                self.tabs[name] = existing[name]
            else:
                ws = _with_sheets_retry(
                    lambda n=name, c=cols: self.book.add_worksheet(
                        title=n, rows=500, cols=max(12, len(c))
                    )
                )
                seed_rows = [cols]
                if name == "Excludes":
                    seed_rows.extend([[kw] for kw in DEFAULT_EXCLUDES_SEED])
                _with_sheets_retry(
                    lambda w=ws, r=seed_rows: w.update(r, range_name="A1", value_input_option="RAW")
                )
                self.tabs[name] = ws

        self.watchlist: list[tuple[int, dict[str, str]]] = []
        self.default_excludes: list[str] = []
        self.shortlist: dict[str, dict] = {}
        self.seen: dict[str, dict] = {}
        self.meta: dict[str, str] = {}
        self.market: dict[str, dict] = {}
        self.dirty_market = False
        self.dry_run_buffer: list[list] = []
        self.ml_feedback_buffer: list[list] = []

        self._prev_row_counts: dict[str, int] = {}
        self.dirty_shortlist = False
        self.dirty_seen = False
        self.dirty_meta = False

    def load(self) -> None:
        now = datetime.now(timezone.utc)

        self.watchlist, _ = _read_rows(self.tabs["Watchlist"])

        excl_rows, _ = _read_rows(self.tabs["Excludes"])
        self.default_excludes = [
            r.get("keyword", "").strip()
            for _, r in excl_rows
            if r.get("keyword", "").strip()
        ]

        raw_shortlist, sl_len = _read_rows(self.tabs["Shortlist"])
        self._prev_row_counts["Shortlist"] = max(sl_len, 1)
        for _, row in raw_shortlist:
            if not any(v.strip() for v in row.values()):
                self.dirty_shortlist = True
                continue
            item_id = row.get("item_id", "").strip()
            end_dt = parse_iso(row.get("end_time", ""))
            if not item_id or not end_dt or end_dt <= now:
                self.dirty_shortlist = True
                continue
            entry = dict(row)
            entry["item_id"] = item_id
            entry["alert_stage"] = safe_int(row.get("alert_stage"), 0)
            self.shortlist[item_id] = entry

        raw_seen, seen_len = _read_rows(self.tabs["Seen_Items"])
        self._prev_row_counts["Seen_Items"] = max(seen_len, 1)
        for _, row in raw_seen:
            if not any(v.strip() for v in row.values()):
                self.dirty_seen = True
                continue
            item_id = row.get("item_id", "").strip()
            exp_dt = parse_iso(row.get("expires_at", ""))
            if not item_id or (exp_dt and exp_dt <= now):
                self.dirty_seen = True
                continue
            entry = dict(row)
            entry["item_id"] = item_id
            self.seen[item_id] = entry

        raw_meta, meta_len = _read_rows(self.tabs["Meta"])
        self._prev_row_counts["Meta"] = max(meta_len, 1)
        for _, row in raw_meta:
            k = row.get("key", "").strip()
            if k:
                self.meta[k] = row.get("value", "")

        raw_market, market_len = _read_rows(self.tabs["Market"])
        self._prev_row_counts["Market"] = max(market_len, 1)
        for _, row in raw_market:
            if row.get("row_key", "").strip():
                self.market[row["row_key"].strip()] = dict(row)

    def set_market(self, key: str, median_ask: float, count: int, checked_at: str) -> None:
        self.market[key] = {
            "row_key": key,
            "median_ask": median_ask,
            "count": count,
            "checked_at": checked_at,
        }
        self.dirty_market = True

    def add_shortlist(self, entry: dict) -> None:
        entry.setdefault("alert_stage", 0)
        self.shortlist[str(entry["item_id"])] = entry
        self.dirty_shortlist = True

    def set_shortlist_stage(self, item_id: str, stage: int) -> None:
        if item_id in self.shortlist and self.shortlist[item_id].get("alert_stage") != stage:
            self.shortlist[item_id]["alert_stage"] = stage
            self.dirty_shortlist = True

    def update_shortlist_end(self, item_id: str, end_time_iso: str) -> None:
        if (
            end_time_iso
            and item_id in self.shortlist
            and self.shortlist[item_id].get("end_time") != end_time_iso
        ):
            self.shortlist[item_id]["end_time"] = end_time_iso
            self.dirty_shortlist = True

    def remove_shortlist(self, item_id: str) -> None:
        if item_id in self.shortlist:
            del self.shortlist[item_id]
            self.dirty_shortlist = True

    def mark_seen(self, item_id: str, status: str, expires_at_iso: str) -> None:
        self.seen[str(item_id)] = {
            "item_id": str(item_id),
            "status": status,
            "expires_at": expires_at_iso,
        }
        self.dirty_seen = True

    def set_meta(self, key: str, value: str) -> None:
        if self.meta.get(key) != str(value):
            self.meta[key] = str(value)
            self.dirty_meta = True

    def buffer_dry_run(self, row: list) -> None:
        self.dry_run_buffer.append(row)

    def buffer_ml_feedback(self, row: list) -> None:
        self.ml_feedback_buffer.append(row)

    def _safe_write_tab(self, name: str, rows: list[list]) -> None:
        """Resize if needed, write new rows starting at A1 first, then clear leftover tail."""
        ws = self.tabs[name]
        payload = [HEADERS[name]] + rows
        new_len = len(payload)
        if new_len > ws.row_count:
            _with_sheets_retry(lambda: ws.resize(rows=new_len + 200))

        _with_sheets_retry(lambda: ws.update(payload, range_name="A1", value_input_option="RAW"))

        prev_len = self._prev_row_counts.get(name, 1)
        if prev_len > new_len:
            last_col = _col_letter(len(HEADERS[name]))
            _with_sheets_retry(lambda: ws.batch_clear([f"A{new_len + 1}:{last_col}{prev_len}"]))
        self._prev_row_counts[name] = new_len

    def save(self) -> None:
        """Write Seen_Items before Shortlist; attempt every dirty tab before raising."""
        first_err: Exception | None = None

        if self.dirty_seen:
            try:
                rows = [
                    [entry.get(col, "") for col in HEADERS["Seen_Items"]]
                    for entry in self.seen.values()
                ]
                self._safe_write_tab("Seen_Items", rows)
                self.dirty_seen = False
            except Exception as exc:
                first_err = first_err or exc

        if self.dirty_shortlist:
            try:
                rows = [
                    [entry.get(col, "") for col in HEADERS["Shortlist"]]
                    for entry in self.shortlist.values()
                ]
                self._safe_write_tab("Shortlist", rows)
                self.dirty_shortlist = False
            except Exception as exc:
                first_err = first_err or exc

        if self.dirty_meta:
            try:
                rows = [[k, v] for k, v in sorted(self.meta.items())]
                self._safe_write_tab("Meta", rows)
                self.dirty_meta = False
            except Exception as exc:
                first_err = first_err or exc

        if self.dirty_market:
            try:
                rows = [[e.get(c, "") for c in HEADERS["Market"]] for e in self.market.values()]
                self._safe_write_tab("Market", rows)
                self.dirty_market = False
            except Exception as exc:
                first_err = first_err or exc

        if self.dry_run_buffer:
            try:
                buf = list(self.dry_run_buffer)
                _with_sheets_retry(
                    lambda: self.tabs["Dry_Run"].append_rows(buf, value_input_option="RAW")
                )
                self.dry_run_buffer.clear()
            except Exception as exc:
                first_err = first_err or exc

        if self.ml_feedback_buffer:
            try:
                fb_buf = list(self.ml_feedback_buffer)
                _with_sheets_retry(
                    lambda: self.tabs["ML_Feedback"].append_rows(
                        fb_buf, value_input_option="RAW"
                    )
                )
                self.ml_feedback_buffer.clear()
            except Exception as exc:
                first_err = first_err or exc

        if first_err is not None:
            raise first_err
