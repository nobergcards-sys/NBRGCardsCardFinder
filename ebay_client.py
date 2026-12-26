import base64
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import requests

OAUTH_TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
BROWSE_SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search"
BROWSE_ITEM_URL = "https://api.ebay.com/buy/browse/v1/item/{item_id}"
BROWSE_SCOPE = "https://api.ebay.com/oauth/api_scope"


class SafeHttpError(Exception):
    """HTTP error carrying only operation name and status code (no secrets/URLs)."""

    def __init__(self, op_name: str, status_code: int):
        self.op_name = op_name
        self.status_code = status_code
        super().__init__(f"{op_name}: HTTP {status_code}")


def _safe_json(resp: requests.Response, op_name: str) -> dict:
    """Parse JSON safely so empty/HTML responses surface as SafeHttpError instead of TypeError."""
    try:
        data = resp.json()
    except ValueError as exc:
        raise SafeHttpError(op_name, resp.status_code or 502) from exc
    return data if isinstance(data, dict) else {}


def _request_with_retry(
    method: str,
    url: str,
    *,
    op_name: str = "http_request",
    params: dict | None = None,
    headers: dict | None = None,
    data: dict | None = None,
    json: dict | None = None,
    json_body: dict | None = None,
    max_attempts: int = 2,
    timeout: int = 15,
    max_backoff: float = 5.0,
    session: requests.Session | None = None,
    **kwargs,
) -> requests.Response:
    """Module-level retry helper (compatible with notifier.py and EbayClient)."""
    if "label" in kwargs and op_name == "http_request":
        op_name = str(kwargs.pop("label"))
    if "retries" in kwargs:
        max_attempts = max(int(kwargs.pop("retries")), 1)

    client = session if session is not None else requests
    payload = json if json is not None else json_body
    last_status = 0

    for attempt in range(1, max_attempts + 1):
        resp = client.request(
            method=method,
            url=url,
            params=params,
            headers=headers,
            data=data,
            json=payload,
            timeout=timeout,
        )
        last_status = resp.status_code

        if resp.status_code == 429:
            retry_after_raw = resp.headers.get("Retry-After", "").strip()
            snippet = (resp.text or "").replace("\n", " ")[:240]
            print(
                f"WARN {op_name} HTTP 429 attempt={attempt}/{max_attempts} "
                f"retry_after={retry_after_raw or 'none'} body={snippet}"
            )
            if attempt >= max_attempts:
                raise SafeHttpError(op_name, 429)

            try:
                wait_s = float(retry_after_raw)
            except ValueError:
                wait_s = 1.5 * attempt
            time.sleep(min(max(wait_s, 0.5), max_backoff))
            continue

        if 500 <= resp.status_code < 600:
            if attempt >= max_attempts:
                raise SafeHttpError(op_name, resp.status_code)
            time.sleep(min(1.5 * attempt, max_backoff))
            continue

        if resp.status_code >= 400:
            raise SafeHttpError(op_name, resp.status_code)

        return resp

    raise SafeHttpError(op_name, last_status or 0)


def _to_float(val, default: float = 0.0) -> float:
    if val in (None, ""):
        return default
    try:
        return float(str(val).replace("$", "").replace(",", "").strip())
    except ValueError:
        return default


def extract_shipping(item: dict, fallback: float = 5.0) -> tuple[float, bool]:
    """Return (shipping_cost, is_estimated) from a Browse API item."""
    options = item.get("shippingOptions")
    if isinstance(options, list) and options:
        first = options[0]
        if isinstance(first, dict):
            cost_obj = first.get("shippingCost")
            if isinstance(cost_obj, dict) and cost_obj.get("value") is not None:
                return max(_to_float(cost_obj.get("value"), fallback), 0.0), False
            if str(first.get("shippingCostType") or "").upper() == "FIXED":
                return 0.0, False
    return float(fallback), True


def next_bid_amount(current_bid: float, bid_count: int = 0) -> float:
    """Approximate eBay's next minimum bid increment from the current bid."""
    if bid_count <= 0:
        return round(max(current_bid, 0.0), 2)
    if current_bid < 1.00:
        inc = 0.05
    elif current_bid < 5.00:
        inc = 0.25
    elif current_bid < 25.00:
        inc = 0.50
    elif current_bid < 100.00:
        inc = 1.00
    elif current_bid < 250.00:
        inc = 2.50
    elif current_bid < 500.00:
        inc = 5.00
    elif current_bid < 1000.00:
        inc = 10.00
    elif current_bid < 2500.00:
        inc = 25.00
    elif current_bid < 5000.00:
        inc = 50.00
    else:
        inc = 100.00
    return round(current_bid + inc, 2)


class EbayClient:
    def __init__(self, client_id: str, client_secret: str, zip_code: str = ""):
        self.client_id = client_id
        self.client_secret = client_secret
        self.zip_code = (zip_code or "").strip()
        self.session = requests.Session()
        self._access_token: str = ""
        self._token_expires_at: float = 0.0
        self.calls = 0  # Browse API calls made this run (daily quota tracking)

    def _get_token(self) -> str:
        now = time.monotonic()
        if self._access_token and now < self._token_expires_at - 60:
            return self._access_token

        raw = f"{self.client_id}:{self.client_secret}".encode("utf-8")
        basic = base64.b64encode(raw).decode("ascii")
        headers = {
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        data = {
            "grant_type": "client_credentials",
            "scope": BROWSE_SCOPE,
        }
        resp = self._request_with_retry(
            "POST",
            OAUTH_TOKEN_URL,
            op_name="ebay_oauth",
            headers=headers,
            data=data,
        )
        payload = _safe_json(resp, "ebay_oauth")
        self._access_token = payload.get("access_token", "")
        expires_in = int(payload.get("expires_in", 7200))
        self._token_expires_at = now + expires_in
        return self._access_token

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._get_token()}",
            "X-EBAY-C-MARKETPLACE-ID": "EBAY_US",
        }
        if self.zip_code:
            headers["X-EBAY-C-ENDUSERCTX"] = f"contextualLocation=country=US,zip={self.zip_code}"
        return headers

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        op_name: str = "ebay_api",
        params: dict | None = None,
        headers: dict | None = None,
        data: dict | None = None,
        json_body: dict | None = None,
        max_attempts: int = 2,
        timeout: int = 15,
        max_backoff: float = 5.0,
    ) -> requests.Response:
        if "/buy/browse/" in url:
            self.calls += 1
        return _request_with_retry(
            method,
            url,
            op_name=op_name,
            params=params,
            headers=headers,
            data=data,
            json_body=json_body,
            max_attempts=max_attempts,
            timeout=timeout,
            max_backoff=max_backoff,
            session=self.session,
        )

    def search_auctions_ending_soon(
        self,
        query: str,
        category_id: str = "212",
        window_minutes: int = 90,
        min_price: float = 0.0,
        limit: int = 200,
    ) -> list[dict]:
        now = datetime.now(timezone.utc)
        end_cutoff = (now + timedelta(minutes=window_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
        filters = [
            "buyingOptions:{AUCTION}",
            f"itemEndDate:[..{end_cutoff}]",
        ]
        if min_price and min_price > 0:
            filters.append(f"price:[{min_price:.2f}..]")
            filters.append("priceCurrency:USD")

        params = {
            "q": query,
            "category_ids": category_id,
            "filter": ",".join(filters),
            "sort": "endingSoonest",
            "limit": min(max(int(limit), 1), 200),
        }
        resp = self._request_with_retry(
            "GET",
            BROWSE_SEARCH_URL,
            op_name="ebay_search",
            params=params,
            headers=self._headers(),
        )
        data = _safe_json(resp, "ebay_search")
        items = data.get("itemSummaries")
        return items if isinstance(items, list) else []

    def search_fixed_price(
        self,
        query: str,
        category_id: str = "212",
        max_price: float = 0.0,
        min_price: float = 0.0,
        limit: int = 25,
    ) -> list[dict]:
        filters = ["buyingOptions:{FIXED_PRICE}"]
        if min_price > 0 and max_price > 0:
            filters.append(f"price:[{min_price:.2f}..{max_price:.2f}]")
        elif min_price > 0:
            filters.append(f"price:[{min_price:.2f}..]")
        elif max_price > 0:
            filters.append(f"price:[..{max_price:.2f}]")
        if min_price > 0 or max_price > 0:
            filters.append("priceCurrency:USD")  # required or eBay ignores the price filter

        params = {
            "q": query,
            "category_ids": category_id,
            "filter": ",".join(filters),
            "sort": "newlyListed",
            "limit": min(max(int(limit), 1), 200),
        }
        resp = self._request_with_retry(
            "GET",
            BROWSE_SEARCH_URL,
            op_name="ebay_bin_search",
            params=params,
            headers=self._headers(),
        )
        data = _safe_json(resp, "ebay_bin_search")
        items = data.get("itemSummaries")
        return items if isinstance(items, list) else []

    def get_item(self, item_id: str) -> dict | None:
        encoded_id = quote(str(item_id), safe="")
        url = BROWSE_ITEM_URL.format(item_id=encoded_id)
        try:
            resp = self._request_with_retry(
                "GET",
                url,
                op_name="ebay_get_item",
                headers=self._headers(),
            )
        except SafeHttpError as exc:
            if exc.status_code == 404:
                return None
            raise
        data = _safe_json(resp, "ebay_get_item")
        return data if data else None
