from datetime import datetime
import time
import requests
from ebay_client import SafeHttpError, _request_with_retry

_SESSION = requests.Session()


def _post_discord_with_retry(webhook_url: str, payload: dict, op_name: str, timeout: int = 15) -> None:
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            resp = _request_with_retry(
                "POST",
                webhook_url,
                op_name=op_name,
                json=payload,
                max_attempts=1,
                timeout=timeout,
                session=_SESSION,
            )
        except SafeHttpError as exc:
            if exc.status_code == 429 and attempt < max_attempts:
                time.sleep(1.5 * attempt)
                continue
            raise

        if resp.status_code == 429 and attempt < max_attempts:
            retry_after = resp.headers.get("Retry-After", "").strip()
            try:
                wait_s = float(retry_after)
            except ValueError:
                wait_s = 1.5 * attempt
            time.sleep(min(max(wait_s, 0.5), 10.0))
            continue

        if not resp.ok:
            raise SafeHttpError(op_name, resp.status_code)
        return


def send_deal_alert(
    webhook_url: str,
    title: str,
    item_url: str,
    image_url: str,
    next_bid: float,
    shipping: float,
    is_est_ship: bool,
    tax: float,
    total: float,
    max_buy: float,
    end_dt: datetime,
    bid_count: int,
    stage: int,
    flag: str = "",
    deal: dict | None = None,
) -> None:
    unix_ts = int(end_dt.timestamp())
    ship_label = f"${shipping:.2f} (est.)" if is_est_ship else f"${shipping:.2f}"
    margin = max_buy - total
    prefix = "🔥 [FINAL CHECK] " if stage == 2 else ""

    price_label = "Price" if stage == 0 else "Next Bid"
    price_text = f"${next_bid:.2f}" if stage == 0 else f"${next_bid:.2f} ({bid_count} bids)"
    if deal:
        prefix += f"+${deal['profit']:.2f} | "

    embed: dict = {
        "title": f"{prefix}{title}"[:256],
        "color": 0xE67E22 if flag else (0xE74C3C if stage == 2 else 0x2ECC71),
        "fields": [
            {"name": price_label, "value": price_text, "inline": True},
            {"name": "Shipping", "value": ship_label, "inline": True},
            {"name": "Est. Tax", "value": f"${tax:.2f}", "inline": True},
            {"name": "Landed Total", "value": f"**${total:.2f}**", "inline": True},
            {"name": "Max Buy", "value": f"${max_buy:.2f} (+${margin:.2f} room)", "inline": True},
            {"name": "Ends", "value": "Buy It Now" if stage == 0 else f"<t:{unix_ts}:R>", "inline": True},
        ],
    }
    if deal:
        embed["fields"] += [
            {"name": "Resale Value", "value": f"${deal['value']:.2f} ({deal['source']})", "inline": True},
            {"name": "Est. Profit", "value": f"**${deal['profit']:.2f}** ({deal['roi']:.0%} ROI)", "inline": True},
        ]
        if deal.get("ask_count"):
            embed["fields"].append(
                {"name": "Median Asking", "value": f"${deal['ask']:.2f} ({deal['ask_count']} listings)", "inline": True}
            )
    if item_url:
        embed["url"] = item_url
    if flag:
        embed["description"] = f"⚠️ **{flag}**"
    if image_url:
        embed["thumbnail"] = {"url": image_url}

    _post_discord_with_retry(webhook_url, {"embeds": [embed]}, "discord_alert", timeout=15)


def send_heartbeat(
    webhook_url: str,
    rows_checked: int,
    candidates_found: int,
    shortlist_size: int,
    dry_run: bool,
) -> None:
    mode = " [DRY RUN]" if dry_run else ""
    msg = (
        f"✅ **eBay Watcher Daily Heartbeat{mode}** — "
        f"Rows checked: **{rows_checked}** | "
        f"Candidates queued: **{candidates_found}** | "
        f"Active shortlist: **{shortlist_size}**"
    )
    _post_discord_with_retry(webhook_url, {"content": msg}, "discord_heartbeat", timeout=15)


def send_failure_alert(webhook_url: str, step: str, detail: str, run_url: str = "") -> None:
    link = f"\nLogs: {run_url}" if run_url else ""
    msg = f"⚠️ **eBay Watcher failed** at step `{step}` — `{detail}`{link}"
    _SESSION.post(webhook_url, json={"content": msg}, timeout=10)
