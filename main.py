import json
import math
import os
import random
import re
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from deals import GRADED_RE, DealConfig, asking_median, row_key
from ebay_client import EbayClient, SafeHttpError, extract_shipping, next_bid_amount
from filters import (
    compile_exclusion_pattern,
    criteria_hash,
    has_required_tokens,
    matches_watchlist_row_with_reason,
)
from ml_gate import GateConfig, TierAGate
from notifier import send_deal_alert, send_failure_alert, send_heartbeat
from sheets_state import SheetsState, parse_iso, safe_int

ET = ZoneInfo("America/New_York")
PT = ZoneInfo("America/Los_Angeles")  # eBay quota resets at midnight Pacific
ISO = "%Y-%m-%dT%H:%M:%SZ"
NOTIFIED_MARKER = "/tmp/notified_failure"

COMC_SELLERS = {"comc", "comc_consignment"}

BIN_HIT_PATTERN = re.compile(
    r"(?:"
    r"/\s*\d{1,4}\b"
    r"|#\s*d\b|\bnumbered\b|\bserial(?:ed)?\b"
    r"|\bauto(?:graph|s)?\b|\bsigned\b|\bon[- ]?card\b|\brpa\b"
    r"|\bssp\b|\bsp\b|\bshort\s*print\b|\bimage\s*variation\b|\bphoto\s*variation\b"
    r"|\bcase\s*hit\b|\bpatch\b|\brelic\b|\bmemorabilia\b|\bjersey\b"
    r"|\b1/1\b|\bone\s+of\s+one\b|\bprinting\s*plate\b|\bsuperfractor\b"
    r"|\bdowntown\b|\bkaboom\b|\bcolor\s*blast\b|\bstained\s*glass\b|\bmanga\b"
    r"|\bsilver\b|\brefractor\b|\bxfractor\b|\bx-fractor\b|\bholo\b|\bspeckle\b|\bnegative\b"
    r"|\boutburst\b|\bcanvas\b|\bclear\s*cut\b|\bgenesis\b|\bzebra\b"
    r"|\bpsa\s*(?:8|9|10)\b"
    r"|\bsir\b|\bir\b|\btg\d+\b|\bspecial\s+illustration\b|\billustration\s+rare\b"
    r")",
    flags=re.IGNORECASE,
)


def where(exc: BaseException) -> str:
    tb = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    if not tb:
        return "unknown:0"
    last = tb[-1]
    filename = last.filename.rsplit("/", 1)[-1]
    return f"{filename}:{last.lineno}"


def is_comc_bin_listing(item: dict, *, is_bin: bool) -> bool:
    if not is_bin:
        return False

    seller = item.get("seller") or {}
    if isinstance(seller, dict):
        username = str(seller.get("username") or "").strip().lower()
        if username == "comc" or username.startswith("comc_") or username in COMC_SELLERS:
            return True

    title = str(item.get("title") or "").lower()
    url = str(item.get("itemWebUrl") or item.get("itemAffiliateWebUrl") or "").lower()
    return "comc" in url or bool(re.search(r"\bcomc\b", title))


def env_float(name: str, default: float) -> float:
    return safe_float(os.environ.get(name), default)


def env_int(name: str, default: int) -> int:
    return safe_int(os.environ.get(name), default)


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def safe_float(val, default: float = 0.0) -> float:
    if val in (None, ""):
        return default
    try:
        num = float(str(val).replace("$", "").replace(",", "").strip())
    except ValueError:
        return default
    return num if math.isfinite(num) else default


def parse_tax_rate(val) -> float | None:
    """Parse a decimal (0.06625) or percent ('6.625%') tax rate. Blank -> 0.0; invalid -> None."""
    if val in (None, ""):
        return 0.0
    s = str(val).strip()
    if not s:
        return 0.0
    is_percent = s.endswith("%")
    if is_percent:
        s = s[:-1].strip()
    try:
        rate = float(s)
    except ValueError:
        return None
    if is_percent:
        rate /= 100.0
    if not (0.0 <= rate < 1.0):
        return None
    return rate


def seen_expiry_for(end_dt: datetime | None, now: datetime) -> str:
    """Expire Seen_Items 1 day after listing/auction end (fallback: 2 days from now)."""
    base = end_dt if end_dt else (now + timedelta(days=1))
    return (base + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_unit_price(item: dict) -> float:
    """Extract current bid or BIN price from an eBay Browse API item."""
    for key in ("price", "currentBidPrice"):
        obj = item.get(key)
        if isinstance(obj, dict) and obj.get("value") is not None:
            val = safe_float(obj.get("value"), -1.0)
            if val >= 0:
                return val
    return -1.0


def fetch_bin_items(
    ebay: EbayClient,
    query: str,
    category_id: str,
    max_buy: float,
    limit: int,
    min_price: float = 0.0,
) -> list[dict]:
    """Call EbayClient BIN search if available; otherwise return empty list safely."""
    for method_name in ("search_fixed_price", "search_bin_newly_listed", "search_buy_it_now"):
        fn = getattr(ebay, method_name, None)
        if callable(fn):
            try:
                res = fn(
                    query=query,
                    category_id=category_id,
                    max_price=max_buy,
                    min_price=min_price,
                    limit=limit,
                )
            except TypeError:
                try:
                    res = fn(query=query, category_id=category_id, max_price=max_buy, limit=limit)
                except TypeError:
                    res = fn(query, category_id, max_buy)
            return res if isinstance(res, list) else []
    return []


def in_hours(spec: str, hour: int) -> bool:
    """'7-1' means 7:00 through 00:59. Blank or unreadable means always."""
    try:
        start, end = (int(x) % 24 for x in spec.split("-"))
    except ValueError:
        return True
    if start == end:
        return True
    return start <= hour < end if start < end else (hour >= start or hour < end)


def prepare_rows(state, deal_cfg, counters, *, use_asking: bool, min_comps: int, deals_only: bool) -> list[dict]:
    """Validate Watchlist rows and work out each one's resale value and price cap."""
    rows = []
    for idx, row in state.watchlist:
        query = row.get("query", "").strip()
        max_buy = safe_float(row.get("max_buy"), 0.0)
        own_value = safe_float(row.get("market_value"), 0.0)
        if not query or (max_buy <= 0 and own_value <= 0):
            continue

        req_tokens = row.get("required_tokens", "").strip()
        req_regex = row.get("required_regex", "").strip()
        if not req_tokens and not req_regex:
            counters["rows_skipped_unfiltered"] += 1
            continue

        compiled_regex = None
        if req_regex:
            try:
                compiled_regex = re.compile(req_regex, flags=re.IGNORECASE)
            except re.error:
                counters["rows_bad_regex"] += 1
                print(f"WARN row#{idx} invalid_regex")
                continue

        tax_rate = parse_tax_rate(row.get("tax_rate"))
        if tax_rate is None:
            counters["rows_bad_tax"] += 1
            print(f"WARN row#{idx} invalid_tax_rate")
            continue

        category_id = row.get("category_id", "").strip() or "212"
        key = row_key(query, req_tokens, req_regex, category_id)
        market = state.market.get(key, {})
        ask = safe_float(market.get("median_ask"), 0.0)
        ask_count = safe_int(market.get("count"), 0)

        value, source = None, ""
        if own_value > 0:
            value, source = own_value, "your sales"
        elif use_asking and ask_count >= min_comps and ask > 0:
            value, source = round(ask * 0.75, 2), "estimate from asking prices"
        if deals_only and not value:
            continue

        cap = deal_cfg.price_cap(max_buy, value)
        if cap <= 0:
            continue

        ai_criteria = row.get("ai_criteria", "").strip()
        rows.append(
            {
                "idx": idx,
                "key": key,
                "query": query,
                "cap": cap,
                "value": value,
                "source": source,
                "ask": ask,
                "ask_count": ask_count,
                "tokens": req_tokens,
                "regex": compiled_regex,
                "tax_rate": tax_rate,
                "excl": compile_exclusion_pattern(row.get("excludes", "").split(",")),
                "ai": ai_criteria,
                "ai_tag": criteria_hash(ai_criteria) if ai_criteria else "",
                "category_id": category_id,
                "bin_every": safe_int(row.get("bin_every_min"), 0),
            }
        )
    return rows


def refresh_market(ebay, state, rows, default_excl_re, now, *, per_run: int, max_age_hours: float) -> None:
    """Keep a daily median asking price per row (a sanity check, NOT sold prices)."""
    def checked(r):
        return parse_iso(state.market.get(r["key"], {}).get("checked_at", "")) or datetime.min.replace(tzinfo=timezone.utc)

    stale = [r for r in rows if now - checked(r) >= timedelta(hours=max_age_hours)]
    for r in sorted(stale, key=checked)[:per_run]:
        try:
            items = ebay.search_fixed_price(r["query"], category_id=r["category_id"], limit=50)
        except SafeHttpError as exc:
            print(f"WARN market row#{r['idx']} {exc}")
            return
        totals = []
        wants_graded = bool(GRADED_RE.search(f"{r['query']} {r['tokens']}"))
        for item in items:
            title = str(item.get("title") or "")
            price = extract_unit_price(item)
            if price < 0 or not has_required_tokens(title, r["tokens"]):
                continue
            if r["regex"] and not r["regex"].search(title):
                continue
            if (r["excl"] and r["excl"].search(title)) or (default_excl_re and default_excl_re.search(title)):
                continue
            if not wants_graded and GRADED_RE.search(title):
                continue
            totals.append(price + extract_shipping(item, fallback=1.5)[0])
        median, count = asking_median(totals)
        state.set_market(r["key"], median, count, now.strftime(ISO))


def deal_info(deal_cfg, total: float, value, source: str, ask: float = 0.0, ask_count: int = 0):
    if not value:
        return None
    profit, roi = deal_cfg.evaluate(total, value)
    return {"value": value, "source": source, "profit": profit, "roi": roi, "ask": ask, "ask_count": ask_count}


def run(step_box: dict) -> int:
    now = datetime.now(timezone.utc)

    step_box["step"] = "read_env"
    ebay_id = os.environ["EBAY_CLIENT_ID"]
    ebay_secret = os.environ["EBAY_CLIENT_SECRET"]
    zip_code = os.environ.get("EBAY_ZIP_CODE", "")
    sheet_id = os.environ["GOOGLE_SHEET_ID"]
    sa_json = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]
    webhook_url = os.environ["DISCORD_WEBHOOK_URL"]
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

    max_gemini = env_int("MAX_GEMINI_CALLS_PER_RUN", 25)
    tier_a_interval = env_int("TIER_A_INTERVAL_MINUTES", 60)
    discovery_window = env_int("DISCOVERY_WINDOW_MINUTES", 90)
    auction_min_price = env_float("AUCTION_MIN_PRICE", 2.0)
    win1_min = env_int("ALERT_WINDOW_1_MINUTES", 30)
    win2_min = env_int("ALERT_WINDOW_2_MINUTES", 10)
    cheap_floor = env_float("CHEAP_FLOOR_RATIO", 0.30)
    ship_fallback = env_float("SHIPPING_FALLBACK", 5.0)
    tax_on_shipping = env_bool("TAX_ON_SHIPPING", True)
    heartbeat_hour_et = env_int("HEARTBEAT_HOUR_ET", 8)
    force_tier_a = env_bool("FORCE_TIER_A", False)
    dry_run = env_bool("DRY_RUN", False)

    enable_bin = env_bool("ENABLE_BIN", True)
    bin_limit_per_row = env_int("BIN_LIMIT_PER_ROW", 25)
    bin_max_rows_per_run = env_int("BIN_MAX_ROWS_PER_RUN", 100)
    bin_interval = env_int("BIN_INTERVAL_MINUTES", 45)
    bin_hours = os.environ.get("BIN_ACTIVE_HOURS_ET", "7-1")
    bin_seen_days = env_int("BIN_SEEN_DAYS", 30)
    call_budget = env_int("DAILY_CALL_BUDGET", 4500)
    call_limit = env_int("DAILY_CALL_LIMIT", 4950)  # hard stop, final auction checks included
    deals_only = env_bool("DEALS_ONLY", False)
    use_asking = env_bool("USE_ASKING_ESTIMATE", True)
    min_comps = env_int("MIN_ASKING_COMPS", 5)
    deal_cfg = DealConfig(
        fee_rate=env_float("FEE_RATE", 0.16),
        fee_fixed=env_float("FEE_FIXED", 0.40),
        sell_ship_cost=env_float("SELL_SHIP_COST", 0.0),
        min_profit=env_float("MIN_PROFIT", 4.0),
        min_roi=env_float("MIN_ROI", 0.35),
    )
    bin_min_price = env_float("BIN_MIN_PRICE", 3.50)
    bin_require_hit = env_bool("BIN_REQUIRE_HIT", True)

    tier_b_max_calls = env_int("TIER_B_MAX_CALLS_PER_RUN", 80)
    tier_b_sleep = env_float("TIER_B_SLEEP_SECONDS", 0.25)
    non_ai_sample_rate = env_float("ML_NON_AI_SAMPLE_RATE", 0.05)

    ml_gate = TierAGate(
        GateConfig(
            mode=os.environ.get("ML_GATE_MODE", "shadow").strip().lower(),
            low_thresh=env_float("ML_LOW_THRESH", 0.18),
            high_thresh=env_float("ML_HIGH_THRESH", 0.85),
            ai_min_price=env_float("ML_AI_MIN_PRICE", 18.0),
            hold_drops_in_active=env_bool("ML_HOLD_DROPS_IN_ACTIVE", False),
            model_path=os.environ.get("ML_MODEL_PATH", "models/tier_a_gate.json"),
            feedback_log_path=os.environ.get("ML_FEEDBACK_LOG_PATH", "/tmp/ml_feedback.jsonl"),
        )
    )

    step_box["step"] = "sheets_load"
    state = SheetsState(sheet_id, sa_json)
    state.load()

    ebay = EbayClient(ebay_id, ebay_secret, zip_code=zip_code)
    default_excl_re = compile_exclusion_pattern(state.default_excludes)

    counters = {
        "tier_a_ran": False,
        "tier_a_aborted_429": False,
        "rows_checked": 0,
        "rows_skipped_unfiltered": 0,
        "rows_bad_tax": 0,
        "rows_bad_regex": 0,
        "added": 0,
        "a_over_max": 0,
        "missing_end_date": 0,
        "bin_rows": 0,
        "bin_comc_filtered": 0,
        "bin_alerted": 0,
        "bin_over_max": 0,
        "bin_too_cheap": 0,
        "bin_no_hit": 0,
        "ai_calls": 0,
        "ai_rejected": 0,
        "ai_errors": 0,
        "ai_capped": 0,
        "ml_held": 0,
        "ml_sent": 0,
        "b_checked": 0,
        "b_skipped_cap": 0,
        "b_rate_limited": 0,
        "b_alerted_s1": 0,
        "b_alerted_s2": 0,
        "b_over_max": 0,
        "bad_items": 0,
        "errors": 0,
    }

    in_error = False
    try:
        today_pt = now.astimezone(PT).strftime("%Y-%m-%d")
        used_before = safe_int(state.meta.get("api_calls"), 0) if state.meta.get("api_day") == today_pt else 0

        def budget_left() -> bool:
            return used_before + ebay.calls < call_budget

        rows = prepare_rows(state, deal_cfg, counters, use_asking=use_asking, min_comps=min_comps, deals_only=deals_only)
        counters["rows_checked"] = len(rows)

        # --- BIN pass: runs every time; each row has its own interval ---
        step_box["step"] = "bin"
        try:
            bin_last = json.loads(state.meta.get("bin_last") or "{}")
        except ValueError:
            bin_last = {}

        def last_bin(r):
            return parse_iso(bin_last.get(r["key"], "")) or datetime.min.replace(tzinfo=timezone.utc)

        due = []
        if enable_bin and in_hours(bin_hours, now.astimezone(ET).hour):
            for r in rows:
                every = r["bin_every"] or bin_interval
                if now - last_bin(r) >= timedelta(minutes=every) - timedelta(seconds=60):
                    due.append(r)
            due.sort(key=lambda r: (r["bin_every"] or bin_interval, last_bin(r)))

        bin_429s = 0
        for r in due[:bin_max_rows_per_run]:
            if not budget_left():
                print("WARN daily call budget reached; BIN paused until midnight Pacific")
                break
            idx, cap, ai_criteria, ai_tag = r["idx"], r["cap"], r["ai"], r["ai_tag"]
            step_box["step"] = f"bin_row_{idx}"
            counters["bin_rows"] += 1
            try:
                bin_items = fetch_bin_items(
                    ebay=ebay,
                    query=r["query"],
                    category_id=r["category_id"],
                    max_buy=cap,
                    limit=bin_limit_per_row,
                    min_price=bin_min_price,
                )
            except SafeHttpError as exc:
                counters["errors"] += 1
                print(f"WARN bin row#{idx} {exc}")
                if exc.status_code == 429:
                    bin_429s += 1
                    if bin_429s >= 2:
                        break
                continue
            bin_last[r["key"]] = now.strftime(ISO)

            before = len(bin_items)
            bin_items = [it for it in bin_items if isinstance(it, dict) and not is_comc_bin_listing(it, is_bin=True)]
            counters["bin_comc_filtered"] += before - len(bin_items)

            for item in bin_items:
                item_id = ""
                try:
                    item_id = str(item.get("itemId", "")).strip()
                    if not item_id or item_id in state.seen:
                        continue
                    end_dt = parse_iso(str(item.get("itemEndDate") or "").strip())
                    # Buy It Now often has no end date; remember it long enough not to re-alert.
                    long_exp = (now + timedelta(days=bin_seen_days)).strftime(ISO)
                    price = extract_unit_price(item)
                    if price < 0:
                        continue

                    title = str(item.get("title") or "")
                    if default_excl_re and default_excl_re.search(title):
                        continue
                    if r["excl"] and r["excl"].search(title):
                        continue
                    if bin_min_price > 0 and price < bin_min_price:
                        counters["bin_too_cheap"] += 1
                        state.mark_seen(item_id, "bin_low_end", long_exp)
                        continue
                    # The "hit" keyword gate only matters when a row has no resale value.
                    if bin_require_hit and not r["value"] and not BIN_HIT_PATTERN.search(title):
                        counters["bin_no_hit"] += 1
                        state.mark_seen(item_id, "bin_no_hit", long_exp)
                        continue

                    # Price check BEFORE the AI call, so over-priced listings cost nothing.
                    # Not marked seen: a later price drop should still be caught.
                    shipping, is_est_ship = extract_shipping(item, fallback=ship_fallback)
                    taxable_base = (price + shipping) if tax_on_shipping else price
                    tax = round(taxable_base * r["tax_rate"], 2)
                    total = round(price + shipping + tax, 2)
                    if total > cap:
                        counters["bin_over_max"] += 1
                        continue

                    if ml_gate.cfg.mode == "active" and ml_gate.cfg.hold_drops_in_active:
                        route = ml_gate.score_and_route(
                            {"item_id": item_id, "title": title, "price": price,
                             "max_buy": cap, "matched_row": idx, "channel": "bin"}
                        )
                        if route["decision"] == "hold" and route["reason"] == "hard_guardrail":
                            counters["ml_held"] += 1
                            ml_gate.log_event(
                                {"item_id": item_id, "matched_row": idx, "channel": "bin", "title": title,
                                 "price": price, "max_buy": cap, "ml_p_good": route["p_good"],
                                 "ml_decision": "hold", "ai_verdict": None, "label": 0,
                                 "source": "ml_active_hold", "weight": 0.25},
                                sheets_state=state,
                            )
                            continue

                    ai_seen_key = f"ai:{item_id}:{ai_tag}" if ai_tag else ""
                    matched, reason, used_ai, ai_verdict, why = matches_watchlist_row_with_reason(
                        title=title,
                        required_tokens=r["tokens"],
                        compiled_regex=r["regex"],
                        ai_criteria=ai_criteria,
                        gemini_api_key=gemini_key,
                        gemini_model=gemini_model,
                        allow_gemini=counters["ai_calls"] < max_gemini,
                        skip_gemini_cached=bool(ai_seen_key and ai_seen_key in state.seen),
                    )
                    if used_ai:
                        counters["ai_calls"] += 1
                    if used_ai or (matched and random.random() < non_ai_sample_rate):
                        ml_route = ml_gate.score_and_route(
                            {"item_id": item_id, "title": title, "price": price,
                             "max_buy": cap, "matched_row": idx, "channel": "bin"}
                        )
                        ml_gate.log_event(
                            {
                                "item_id": item_id,
                                "matched_row": idx,
                                "channel": "bin",
                                "title": title,
                                "price": price,
                                "max_buy": cap,
                                "ml_p_good": ml_route["p_good"],
                                "ml_decision": ml_route["decision"],
                                "ai_verdict": ai_verdict,
                                "reason": why,
                                "label": (1 if ai_verdict else 0) if used_ai else 1,
                                "source": "gemini_teacher" if used_ai else "regex_sample",
                                "weight": 0.55 if used_ai else 0.35,
                            },
                            sheets_state=state,
                        )

                    if not matched:
                        if reason == "ai_rejected" and ai_seen_key:
                            state.mark_seen(ai_seen_key, "rejected", long_exp)
                            counters["ai_rejected"] += 1
                        elif reason == "ai_error":
                            counters["ai_errors"] += 1  # not cached: retried next pass
                        elif reason == "ai_capped":
                            counters["ai_capped"] += 1
                        continue

                    flags = ["BIN"]
                    if total < (cap * cheap_floor):
                        flags.append("Suspiciously cheap — verify listing")
                    if reason == "ai_unchecked":
                        flags.append("Not AI checked")
                    if r["source"].startswith("estimate"):
                        flags.append("No sales history — verify value")
                    elif r["ask_count"] >= min_comps and r["value"] and r["ask"] * 0.85 < r["value"]:
                        flags.append("Asking prices suggest your value is high")
                    flag = " | ".join(flags)
                    deal = deal_info(deal_cfg, total, r["value"], r["source"], r["ask"], r["ask_count"])

                    item_url = str(item.get("itemWebUrl") or "")
                    img_obj = item.get("image")
                    image_url = str((img_obj.get("imageUrl") if isinstance(img_obj, dict) else "") or "")

                    if dry_run:
                        note = f"{flag} | est profit ${deal['profit']:.2f}" if deal else flag
                        state.buffer_dry_run(
                            [now.strftime(ISO), "BIN", end_dt.strftime(ISO) if end_dt else "", title, price,
                             shipping, "yes" if is_est_ship else "no", tax, total, cap, note, item_url]
                        )
                        seen_status = "bin_dry_run"
                    else:
                        try:
                            send_deal_alert(
                                webhook_url=webhook_url,
                                title=f"[BIN] {title}",
                                item_url=item_url,
                                image_url=image_url,
                                next_bid=price,
                                shipping=shipping,
                                is_est_ship=is_est_ship,
                                tax=tax,
                                total=total,
                                max_buy=cap,
                                end_dt=end_dt or (now + timedelta(days=7)),
                                bid_count=0,
                                stage=0,
                                flag=flag,
                                deal=deal,
                            )
                        except Exception as alert_exc:
                            counters["errors"] += 1
                            print(f"WARN bin_alert at {where(alert_exc)}: {type(alert_exc).__name__}: {alert_exc}")
                            continue
                        seen_status = "bin_alerted"

                    state.mark_seen(item_id, seen_status, long_exp)
                    counters["bin_alerted"] += 1
                except Exception as exc:
                    counters["bad_items"] += 1
                    print(f"WARN bin_item at {where(exc)}: {type(exc).__name__}")
                    if item_id:
                        state.mark_seen(item_id, "bad_item", seen_expiry_for(None, now))

        state.set_meta("bin_last", json.dumps({r["key"]: bin_last[r["key"]] for r in rows if r["key"] in bin_last}))
        state.set_meta("daily_candidates_found", str(safe_int(state.meta.get("daily_candidates_found"), 0) + counters["bin_alerted"]))

        # --- TIER A: Discovery Sweep (Auctions -> Shortlist) ---
        step_box["step"] = "tier_a"
        last_tier_a = parse_iso(state.meta.get("last_tier_a", ""))
        tier_a_due = force_tier_a or not last_tier_a or (now - last_tier_a) >= timedelta(minutes=tier_a_interval)

        if tier_a_due:
            counters["tier_a_ran"] = True
            tier_a_row_errors = 0
            tier_a_429s = 0
            tier_a_aborted_429 = False
            tier_a_cut_short = False
            tier_a_searched = 0

            for r in rows:
                if tier_a_aborted_429:
                    break
                if not budget_left():
                    tier_a_cut_short = True
                    break
                tier_a_searched += 1
                idx, max_buy, ai_criteria, ai_tag = r["idx"], r["cap"], r["ai"], r["ai_tag"]
                query, category_id, tax_rate = r["query"], r["category_id"], r["tax_rate"]
                req_tokens, compiled_regex, row_excl_re = r["tokens"], r["regex"], r["excl"]
                step_box["step"] = f"tier_a_row_{idx}"

                # 1) Auctions ending soon -> Shortlist (Tier B; COMC auctions intentionally allowed)
                try:
                    items = ebay.search_auctions_ending_soon(
                        query=query,
                        category_id=category_id,
                        window_minutes=discovery_window,
                        min_price=auction_min_price,
                    )
                except TypeError:
                    items = ebay.search_auctions_ending_soon(
                        query=query,
                        category_id=category_id,
                        window_minutes=discovery_window,
                    )
                except SafeHttpError as exc:
                    counters["errors"] += 1
                    tier_a_row_errors += 1
                    print(f"WARN row#{idx} {exc}")
                    if exc.status_code == 429:
                        tier_a_429s += 1
                        if tier_a_429s >= 2:
                            tier_a_aborted_429 = True
                            counters["tier_a_aborted_429"] = True
                            time.sleep(3.0)
                            break
                    items = []

                for item in items:
                    item_id = ""
                    try:
                        if not isinstance(item, dict):
                            continue
                        item_id = str(item.get("itemId", "")).strip()
                        if not item_id or item_id in state.seen or item_id in state.shortlist:
                            continue

                        end_raw = str(item.get("itemEndDate") or "").strip()
                        end_dt = parse_iso(end_raw)
                        if not end_dt:
                            counters["missing_end_date"] += 1
                            continue
                        if end_dt <= now:
                            continue

                        cur_bid = extract_unit_price(item)
                        if cur_bid >= 0 and cur_bid > max_buy:
                            counters["a_over_max"] += 1
                            continue

                        title = str(item.get("title") or "")
                        if default_excl_re and default_excl_re.search(title):
                            continue
                        if row_excl_re and row_excl_re.search(title):
                            continue

                        ml_route = ml_gate.score_and_route(
                            {
                                "item_id": item_id,
                                "title": title,
                                "price": cur_bid if cur_bid >= 0 else 0.0,
                                "max_buy": max_buy,
                                "matched_row": idx,
                                "channel": "auction",
                            }
                        )
                        if (
                            ml_gate.cfg.mode == "active"
                            and ml_gate.cfg.hold_drops_in_active
                            and ml_route["decision"] == "hold"
                            and ml_route["reason"] == "hard_guardrail"
                        ):
                            counters["ml_held"] += 1
                            ml_gate.log_event(
                                {
                                    "item_id": item_id,
                                    "matched_row": idx,
                                    "channel": "auction",
                                    "title": title,
                                    "price": cur_bid,
                                    "max_buy": max_buy,
                                    "ml_p_good": ml_route["p_good"],
                                    "ml_decision": "hold",
                                    "ai_verdict": None,
                                    "label": 0,
                                    "source": "ml_active_hold",
                                    "weight": 0.25,
                                },
                                sheets_state=state,
                            )
                            continue

                        ai_seen_key = f"ai:{item_id}:{ai_tag}" if ai_tag else ""
                        matched, reason, used_ai, ai_verdict, why = matches_watchlist_row_with_reason(
                            title=title,
                            required_tokens=req_tokens,
                            compiled_regex=compiled_regex,
                            ai_criteria=ai_criteria,
                            gemini_api_key=gemini_key,
                            gemini_model=gemini_model,
                            allow_gemini=counters["ai_calls"] < max_gemini,
                            skip_gemini_cached=bool(ai_seen_key and ai_seen_key in state.seen),
                        )

                        if used_ai:
                            counters["ai_calls"] += 1
                            ml_gate.log_event(
                                {
                                    "item_id": item_id,
                                    "matched_row": idx,
                                    "channel": "auction",
                                    "title": title,
                                    "price": cur_bid,
                                    "max_buy": max_buy,
                                    "ml_p_good": ml_route["p_good"],
                                    "ml_decision": ml_route["decision"],
                                    "ai_verdict": ai_verdict,
                                    "reason": why,
                                    "label": 1 if ai_verdict else 0,
                                    "source": "gemini_teacher",
                                    "weight": 0.55,
                                },
                                sheets_state=state,
                            )
                        elif matched and non_ai_sample_rate > 0 and random.random() < non_ai_sample_rate:
                            ml_gate.log_event(
                                {
                                    "item_id": item_id,
                                    "matched_row": idx,
                                    "channel": "auction",
                                    "title": title,
                                    "price": cur_bid,
                                    "max_buy": max_buy,
                                    "ml_p_good": ml_route["p_good"],
                                    "ml_decision": ml_route["decision"],
                                    "ai_verdict": None,
                                    "label": 1,
                                    "source": "regex_sample",
                                    "weight": 0.35,
                                },
                                sheets_state=state,
                            )

                        if not matched:
                            exp_iso = seen_expiry_for(end_dt, now)
                            if reason == "ai_rejected" and ai_seen_key:
                                state.mark_seen(ai_seen_key, "rejected", exp_iso)
                                counters["ai_rejected"] += 1
                            elif reason == "ai_error":
                                counters["ai_errors"] += 1
                            elif reason == "ai_capped":
                                counters["ai_capped"] += 1
                            continue

                        img_obj = item.get("image")
                        image_url = img_obj.get("imageUrl", "") if isinstance(img_obj, dict) else ""

                        state.add_shortlist(
                            {
                                "item_id": item_id,
                                "end_time": end_raw,
                                "title": title,
                                "matched_row": idx,
                                "max_buy": max_buy,
                                "tax_rate": tax_rate,
                                "item_url": str(item.get("itemWebUrl") or ""),
                                "image_url": str(image_url or ""),
                                "alert_stage": 0,
                                "ml_priority": ml_route["priority"],
                                "market_value": r["value"] or "",
                                "value_source": r["source"],
                            }
                        )
                        counters["added"] += 1
                    except Exception as exc:
                        counters["bad_items"] += 1
                        print(f"WARN tier_a_item at {where(exc)}: {type(exc).__name__}")
                        if item_id:
                            state.mark_seen(item_id, "bad_item", seen_expiry_for(None, now))
                        continue

            prev_rows = safe_int(state.meta.get("daily_rows_checked"), 0)
            prev_cand = safe_int(state.meta.get("daily_candidates_found"), 0)
            state.set_meta("daily_rows_checked", str(prev_rows + tier_a_searched))
            state.set_meta("daily_candidates_found", str(prev_cand + counters["added"]))

            if not tier_a_aborted_429 and not tier_a_cut_short and (
                counters["rows_checked"] == 0 or tier_a_row_errors < counters["rows_checked"]
            ):
                state.set_meta("last_tier_a", now.strftime("%Y-%m-%dT%H:%M:%SZ"))

        step_box["step"] = "market"
        if use_asking and budget_left():
            refresh_market(ebay, state, rows, default_excl_re, now,
                           per_run=env_int("MARKET_ROWS_PER_RUN", 2),
                           max_age_hours=env_float("MARKET_MAX_AGE_HOURS", 24.0))

        # --- TIER B: Two-Stage Final-Stretch Check (Auctions) ---
        step_box["step"] = "tier_b"
        cutoff_1 = now + timedelta(minutes=win1_min)
        cutoff_2 = now + timedelta(minutes=win2_min)

        shortlist_items = sorted(
            state.shortlist.items(),
            key=lambda kv: safe_float(kv[1].get("ml_priority"), 0.5),
            reverse=True,
        )

        for item_id, entry in shortlist_items:
            try:
                if item_id in state.seen:
                    state.remove_shortlist(item_id)
                    continue

                end_dt = parse_iso(entry.get("end_time", ""))
                if not end_dt or end_dt <= now:
                    state.remove_shortlist(item_id)
                    continue

                stage = safe_int(entry.get("alert_stage"), 0)
                if end_dt <= cutoff_2 and stage < 2:
                    target_stage = 2
                elif end_dt <= cutoff_1 and stage < 1:
                    target_stage = 1
                else:
                    continue

                if counters["b_checked"] >= tier_b_max_calls:
                    counters["b_skipped_cap"] += 1
                    continue

                if used_before + ebay.calls >= call_limit:
                    counters["b_skipped_cap"] += 1
                    continue

                counters["b_checked"] += 1
                try:
                    item = ebay.get_item(item_id)
                except SafeHttpError as exc:
                    counters["errors"] += 1
                    print(f"WARN tier_b {exc}")
                    if exc.status_code == 429:
                        counters["b_rate_limited"] += 1
                        time.sleep(2.0)
                        break
                    continue

                if tier_b_sleep > 0:
                    time.sleep(tier_b_sleep)

                if not item:
                    state.remove_shortlist(item_id)
                    continue

                live_end_raw = str(item.get("itemEndDate") or "").strip()
                live_end = parse_iso(live_end_raw) or end_dt
                if live_end <= now:
                    state.remove_shortlist(item_id)
                    continue
                if live_end_raw and live_end != end_dt:
                    state.update_shortlist_end(item_id, live_end_raw)

                bid_count = safe_int(item.get("bidCount"), 0)
                min_bid_obj = item.get("minimumPriceToBid")
                if isinstance(min_bid_obj, dict) and min_bid_obj.get("value") is not None:
                    next_bid = safe_float(min_bid_obj.get("value"), -1.0)
                else:
                    current_bid = extract_unit_price(item)
                    next_bid = next_bid_amount(current_bid, bid_count) if current_bid >= 0 else -1.0

                if next_bid < 0:
                    continue

                shipping, is_est_ship = extract_shipping(item, fallback=ship_fallback)
                tax_rate = parse_tax_rate(entry.get("tax_rate"))
                if tax_rate is None:
                    raise ValueError("invalid_tax_rate")

                taxable_base = (next_bid + shipping) if tax_on_shipping else next_bid
                tax = round(taxable_base * tax_rate, 2)
                total = round(next_bid + shipping + tax, 2)
                max_buy = safe_float(entry.get("max_buy"), 0.0)
                exp_iso = seen_expiry_for(live_end, now)

                if total > max_buy:
                    state.mark_seen(item_id, "over_max", exp_iso)
                    state.remove_shortlist(item_id)
                    counters["b_over_max"] += 1
                    continue

                flags: list[str] = []
                if total < (max_buy * cheap_floor):
                    flags.append("Suspiciously cheap — verify listing")
                if item.get("reservePriceMet") is False:
                    flags.append("Reserve not met")
                value = safe_float(entry.get("market_value"), 0.0)
                if str(entry.get("value_source", "")).startswith("estimate"):
                    flags.append("No sales history — verify value")
                flag = " | ".join(flags)
                deal = deal_info(deal_cfg, total, value, str(entry.get("value_source", "")))

                title = str(item.get("title") or entry.get("title") or "eBay Auction")
                item_url = str(item.get("itemWebUrl") or entry.get("item_url") or "")
                img_obj = item.get("image")
                image_url = str(
                    (img_obj.get("imageUrl") if isinstance(img_obj, dict) else "")
                    or entry.get("image_url")
                    or ""
                )

                if dry_run:
                    state.buffer_dry_run(
                        [
                            now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            target_stage,
                            live_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            title,
                            next_bid,
                            shipping,
                            "yes" if is_est_ship else "no",
                            tax,
                            total,
                            max_buy,
                            flag,
                            item_url,
                        ]
                    )
                else:
                    try:
                        send_deal_alert(
                            webhook_url=webhook_url,
                            title=title,
                            item_url=item_url,
                            image_url=image_url,
                            next_bid=next_bid,
                            shipping=shipping,
                            is_est_ship=is_est_ship,
                            tax=tax,
                            total=total,
                            max_buy=max_buy,
                            end_dt=live_end,
                            bid_count=bid_count,
                            stage=target_stage,
                            flag=flag,
                            deal=deal,
                        )
                    except Exception as alert_exc:
                        counters["errors"] += 1
                        print(
                            f"WARN tier_b_alert at {where(alert_exc)}: "
                            f"{type(alert_exc).__name__}: {alert_exc}"
                        )
                        continue

                if target_stage == 1:
                    state.set_shortlist_stage(item_id, 1)
                    counters["b_alerted_s1"] += 1
                else:
                    state.mark_seen(item_id, "dry_run" if dry_run else "alerted", exp_iso)
                    state.remove_shortlist(item_id)
                    counters["b_alerted_s2"] += 1
            except Exception as exc:
                counters["bad_items"] += 1
                print(f"WARN tier_b_item at {where(exc)}: {type(exc).__name__}")
                state.mark_seen(item_id, "bad_item", seen_expiry_for(None, now))
                state.remove_shortlist(item_id)
                continue

        # --- Daily Heartbeat ---
        step_box["step"] = "heartbeat"
        now_et = now.astimezone(ET)
        today_str = now_et.strftime("%Y-%m-%d")
        if state.meta.get("last_heartbeat_date") != today_str and now_et.hour >= heartbeat_hour_et:
            try:
                send_heartbeat(
                    webhook_url=webhook_url,
                    rows_checked=safe_int(state.meta.get("daily_rows_checked"), 0),
                    candidates_found=safe_int(state.meta.get("daily_candidates_found"), 0),
                    shortlist_size=len(state.shortlist),
                    dry_run=dry_run,
                )
                state.set_meta("last_heartbeat_date", today_str)
                state.set_meta("daily_rows_checked", "0")
                state.set_meta("daily_candidates_found", "0")
            except Exception as hb_exc:
                counters["errors"] += 1
                print(f"WARN heartbeat at {where(hb_exc)}: {type(hb_exc).__name__}: {hb_exc}")
    except BaseException:
        in_error = True
        raise
    finally:
        saved_step = step_box["step"]
        day = now.astimezone(PT).strftime("%Y-%m-%d")
        spent = safe_int(state.meta.get("api_calls"), 0) if state.meta.get("api_day") == day else 0
        state.set_meta("api_day", day)
        state.set_meta("api_calls", str(spent + ebay.calls))
        try:
            step_box["step"] = "sheets_save"
            state.save()
        except Exception as save_exc:
            print(f"WARN sheets_save at {where(save_exc)}: {type(save_exc).__name__}")
            if not in_error:
                raise
            step_box["step"] = saved_step
        else:
            step_box["step"] = saved_step

    print(
        f"Run OK | dry_run={dry_run} tier_a={counters['tier_a_ran']} "
        f"abort_429={counters['tier_a_aborted_429']} "
        f"rows={counters['rows_checked']} skip_unfilt={counters['rows_skipped_unfiltered']} "
        f"bad_tax={counters['rows_bad_tax']} bad_re={counters['rows_bad_regex']} "
        f"added={counters['added']} a_over={counters['a_over_max']} "
        f"missing_end={counters['missing_end_date']} | "
        f"bin_rows={counters['bin_rows']} bin_comc={counters['bin_comc_filtered']} "
        f"bin_ok={counters['bin_alerted']} bin_over={counters['bin_over_max']} "
        f"bin_low={counters['bin_too_cheap']} bin_nohit={counters['bin_no_hit']} | "
        f"ai calls={counters['ai_calls']} rej={counters['ai_rejected']} "
        f"err={counters['ai_errors']} cap={counters['ai_capped']} "
        f"ml_hold={counters['ml_held']} ml_sent={counters['ml_sent']} | "
        f"tier_b chk={counters['b_checked']} skip_cap={counters['b_skipped_cap']} "
        f"rl={counters['b_rate_limited']} s1={counters['b_alerted_s1']} "
        f"s2={counters['b_alerted_s2']} over={counters['b_over_max']} | "
        f"bad={counters['bad_items']} errors={counters['errors']} | "
        f"shortlist={len(state.shortlist)} seen={len(state.seen)} calls_today={state.meta.get('api_calls')}"
    )
    return 0


def _notify_fatal(step: str, detail: str) -> None:
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "")
    run_url = os.environ.get("RUN_URL", "")
    if not webhook_url:
        return
    try:
        send_failure_alert(webhook_url, step, detail, run_url)
        with open(NOTIFIED_MARKER, "w", encoding="utf-8") as f:
            f.write("1")
    except Exception:
        pass


def run_once() -> int:
    step_box = {"step": "startup"}
    try:
        return run(step_box)
    except SafeHttpError as exc:
        detail = str(exc)
    except Exception as exc:
        detail = type(exc).__name__
    print(f"FATAL step={step_box['step']} {detail}")
    if not os.path.exists(NOTIFIED_MARKER):
        _notify_fatal(step_box["step"], detail)
    return 1


def main() -> int:
    # Always allow a fresh failure alert at start-up.
    if os.path.exists(NOTIFIED_MARKER):
        os.remove(NOTIFIED_MARKER)
    if "--loop" not in sys.argv:
        return run_once()
    pause = max(env_int("LOOP_SECONDS", 120), 60)
    while True:
        if run_once() == 0 and os.path.exists(NOTIFIED_MARKER):
            os.remove(NOTIFIED_MARKER)  # recovered, so the next failure alerts again
        time.sleep(pause)


if __name__ == "__main__":
    sys.exit(main())
