import base64
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
import requests

OAUTH_URL = "https://api.ebay.com/identity/v1/oauth2/token"
BROWSE_BASE = "https://api.ebay.com/buy/browse/v1"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class SafeHttpError(Exception):
    """Error carrying only a status code or class name — never URLs or secrets."""

    def __init__(self, label: str, status_code: int | None = None):
        self.label = label
        self.status_code = status_code
        msg = f"{label}: HTTP {status_code}" if status_code else label
        super().__init__(msg)


def _request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    label: str,
    max_attempts: int = 3,
    timeout: int = 20,
    **kwargs,
) -> requests.Response:
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as exc:
            if attempt == max_attempts:
                raise SafeHttpError(f"{label} ({type(exc).__name__})") from None
            time.sleep(2 ** (attempt - 1))
            continue

        if resp.status_code in RETRYABLE_STATUS and attempt < max_attempts:
            retry_after = resp.headers.get("Retry-After")
            try:
                delay = min(max(float(retry_after), 0.5), 15.0) if retry_after else 2 ** (attempt - 1)
            except ValueError:
                delay = 2 ** (attempt - 1)
            time.sleep(delay)
            continue

        return resp

    raise SafeHttpError(f"{label} (exhausted retries)")


def _safe_json(resp: requests.Response, label: str) -> dict:
    try:
        data = resp.json()
    except ValueError:
        raise SafeHttpError(f"{label}_bad_json", resp.status_code) from None
    if not isinstance(data, dict):
        raise SafeHttpError(f"{label}_bad_json", resp.status_code)
    return data


def next_bid_amount(current_bid: float, bid_count: int) -> float:
    """Fallback eBay US proxy bid increment table."""
    if bid_count <= 0:
        return round(current_bid, 2)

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


def _is_pickup_option(opt: dict) -> bool:
    for field in ("type", "shippingCostType", "shippingServiceCode", "shippingCarrierCode"):
        val = str(opt.get(field) or "").lower()
        if "pickup" in val:
            return True
    return False


def extract_shipping(item: dict, fallback: float = 5.0) -> tuple[float, bool]:
    """Return (cheapest_non_pickup_shipping_cost, is_estimated)."""
    costs: list[float] = []
    for opt in item.get("shippingOptions") or []:
        if not isinstance(opt, dict) or _is_pickup_option(opt):
            continue
        cost_obj = opt.get("shippingCost")
        if isinstance(cost_obj, dict) and cost_obj.get("value") is not None:
            try:
                costs.append(float(cost_obj["value"]))
            except (TypeError, ValueError):
                pass
    if costs:
        return min(costs), False
    return fallback, True


class EbayClient:
    def __init__(
        self,
        client_id: str,
        client_secret: str,
        zip_code: str,
        marketplace: str = "EBAY_US",
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.zip_code = zip_code.strip()
        self.marketplace = marketplace
        self.session = requests.Session()
        self._token: str | None = None

    def _ensure_token(self) -> str:
        """Fetch OAuth token lazily on first API call; never persisted."""
        if self._token:
            return self._token

        raw = f"{self.client_id}:{self.client_secret}".encode("utf-8")
        encoded = base64.b64encode(raw).decode("utf-8")
        resp = _request_with_retry(
            self.session,
            "POST",
            OAUTH_URL,
            label="ebay_oauth",
            timeout=15,
            headers={
                "Authorization": f"Basic {encoded}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={
                "grant_type": "client_credentials",
                "scope": "https://api.ebay.com/oauth/api_scope",
            },
        )
        if not resp.ok:
            raise SafeHttpError("ebay_oauth", resp.status_code)
        data = _safe_json(resp, "ebay_oauth")
        token = data.get("access_token")
        if not token:
            raise SafeHttpError("ebay_oauth_no_token", resp.status_code)
        self._token = str(token)
        return self._token

    def _headers(self) -> dict:
        headers = {
            "Authorization": f"Bearer {self._ensure_token()}",
            "X-EBAY-C-MARKETPLACE-ID": self.marketplace,
            "Accept": "application/json",
        }
        if self.zip_code:
            ctx = f"contextualLocation=country%3DUS%2Czip%3D{quote(self.zip_code, safe='')}"
            headers["X-EBAY-C-ENDUSERCTX"] = ctx
        return headers

    def search_auctions_ending_soon(
        self,
        query: str,
        category_id: str = "212",
        window_minutes: int = 90,
        limit: int = 200,
        min_price: float = 0.0,
        max_price: float | None = None,
    ) -> list[dict]:
        """Tier A: auctions ending between now+1m and now+window_minutes."""
        now = datetime.now(timezone.utc)
        start_iso = (now + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        end_iso = (now + timedelta(minutes=window_minutes)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

        filters = [
            "buyingOptions:{AUCTION}",
            f"itemEndDate:[{start_iso}..{end_iso}]",
        ]
        if min_price > 0 and max_price is not None and max_price > 0:
            filters.append(f"price:[{min_price:.2f}..{max_price:.2f}],priceCurrency:USD")
        elif min_price > 0:
            filters.append(f"price:[{min_price:.2f}..],priceCurrency:USD")
        elif max_price is not None and max_price > 0:
            filters.append(f"price:[..{max_price:.2f}],priceCurrency:USD")

        params = {
            "q": query,
            "filter": ",".join(filters),
            "sort": "endingSoonest",
            "limit": min(max(limit, 1), 200),
        }
        if category_id:
            params["category_ids"] = str(category_id).strip()

        resp = _request_with_retry(
            self.session,
            "GET",
            f"{BROWSE_BASE}/item_summary/search",
            label="ebay_search",
            headers=self._headers(),
            params=params,
        )
        if not resp.ok:
            raise SafeHttpError("ebay_search", resp.status_code)
        summaries = _safe_json(resp, "ebay_search").get("itemSummaries")
        return summaries if isinstance(summaries, list) else []

    def search_fixed_price(
        self,
        query: str,
        category_id: str = "212",
        max_price: float | None = None,
        min_price: float = 0.0,
        limit: int = 25,
    ) -> list[dict]:
        """Buy It Now (FIXED_PRICE) newly listed items for instant alerting."""
        filters = ["buyingOptions:{FIXED_PRICE}"]
        if min_price > 0 and max_price is not None and max_price > 0:
            filters.append(f"price:[{min_price:.2f}..{max_price:.2f}],priceCurrency:USD")
        elif min_price > 0:
            filters.append(f"price:[{min_price:.2f}..],priceCurrency:USD")
        elif max_price is not None and max_price > 0:
            filters.append(f"price:[..{max_price:.2f}],priceCurrency:USD")

        params = {
            "q": query,
            "filter": ",".join(filters),
            "sort": "newlyListed",
            "limit": min(max(limit, 1), 200),
        }
        if category_id:
            params["category_ids"] = str(category_id).strip()

        resp = _request_with_retry(
            self.session,
            "GET",
            f"{BROWSE_BASE}/item_summary/search",
            label="ebay_bin_search",
            headers=self._headers(),
            params=params,
        )
        if not resp.ok:
            raise SafeHttpError("ebay_bin_search", resp.status_code)
        summaries = _safe_json(resp, "ebay_bin_search").get("itemSummaries")
        return summaries if isinstance(summaries, list) else []

    def get_item(self, item_id: str) -> dict | None:
        """Tier B: fetch a single item by its RESTful ID."""
        encoded_id = quote(str(item_id), safe="")
        resp = _request_with_retry(
            self.session,
            "GET",
            f"{BROWSE_BASE}/item/{encoded_id}",
            label="ebay_get_item",
            headers=self._headers(),
        )
        if resp.status_code in (404, 410):
            return None
        if not resp.ok:
            raise SafeHttpError("ebay_get_item", resp.status_code)
        return _safe_json(resp, "ebay_get_item")
