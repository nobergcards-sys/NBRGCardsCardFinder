import math
import os
import random
import re
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from ebay_client import EbayClient, SafeHttpError, extract_shipping, next_bid_amount
from filters import compile_exclusion_pattern, criteria_hash, matches_watchlist_row_detailed
from ml_gate import GateConfig, TierAGate
from notifier import send_deal_alert, send_failure_alert, send_heartbeat
from sheets_state import SheetsState, parse_iso, safe_int

ET = ZoneInfo("America/New_York")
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

    max_gemini = env_int("MAX_GEMINI_CALLS_PER_RUN", 15)
    tier_a_interval = env_int("TIER_A_INTERVAL_MINUTES", 45)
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
        # --- TIER A: Discovery Sweep (Auctions -> Shortlist; BIN -> Direct Alert) ---
        step_box["step"] = "tier_a"
        last_tier_a = parse_iso(state.meta.get("last_tier_a", ""))
        tier_a_due = force_tier_a or not last_tier_a or (now - last_tier_a) >= timedelta(minutes=tier_a_interval)

        if tier_a_due:
            counters["tier_a_ran"] = True
            tier_a_row_errors = 0
            tier_a_429s = 0
            tier_a_aborted_429 = False

            for idx, row in state.watchlist:
                if tier_a_aborted_429:
                    break

                step_box["step"] = f"tier_a_row_{idx}"
                query = row.get("query", "").strip()
                max_buy = safe_float(row.get("max_buy"), 0.0)
                if not query or max_buy <= 0:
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

                counters["rows_checked"] += 1
                row_excl_re = compile_exclusion_pattern(row.get("excludes", "").split(","))
                ai_criteria = row.get("ai_criteria", "").strip()
                ai_tag = criteria_hash(ai_criteria) if ai_criteria else ""
                category_id = row.get("category_id", "").strip() or "212"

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
                        if (
                            ml_gate.cfg.mode == "active"
                            and ml_route["decision"] == "send_now"
                            and not ai_criteria
                        ):
                            matched, reason, used_ai, ai_verdict = True, "ml_send_now", False, None
                            counters["ml_sent"] += 1
                        else:
                            matched, reason, used_ai, ai_verdict = matches_watchlist_row_detailed(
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
                            elif reason == "ai_error" and ai_seen_key:
                                state.mark_seen(ai_seen_key, "ai_error", exp_iso)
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
                            }
                        )
                        counters["added"] += 1
                    except Exception as exc:
                        counters["bad_items"] += 1
                        print(f"WARN tier_a_item at {where(exc)}: {type(exc).__name__}")
                        if item_id:
                            state.mark_seen(item_id, "bad_item", seen_expiry_for(None, now))
                        continue

                # 2) Buy It Now (FIXED_PRICE) -> Instant alert & mark seen (skip Shortlist)
                if enable_bin and counters["bin_rows"] < bin_max_rows_per_run:
                    counters["bin_rows"] += 1
                    try:
                        bin_items = fetch_bin_items(
                            ebay=ebay,
                            query=query,
                            category_id=category_id,
                            max_buy=max_buy,
                            limit=bin_limit_per_row,
                            min_price=bin_min_price,
                        )
                    except SafeHttpError as exc:
                        counters["errors"] += 1
                        tier_a_row_errors += 1
                        print(f"WARN bin row#{idx} {exc}")
                        if exc.status_code == 429:
                            tier_a_429s += 1
                            if tier_a_429s >= 2:
                                tier_a_aborted_429 = True
                                counters["tier_a_aborted_429"] = True
                                time.sleep(3.0)
                                break
                        bin_items = []

                    before_bin_count = len(bin_items)
                    bin_items = [
                        it
                        for it in bin_items
                        if not (isinstance(it, dict) and is_comc_bin_listing(it, is_bin=True))
                    ]
                    counters["bin_comc_filtered"] += before_bin_count - len(bin_items)

                    for item in bin_items:
                        item_id = ""
                        try:
                            if not isinstance(item, dict):
                                continue
                            item_id = str(item.get("itemId", "")).strip()
                            if not item_id or item_id in state.seen:
                                continue

                            end_raw = str(item.get("itemEndDate") or "").strip()
                            end_dt = parse_iso(end_raw)
                            exp_iso = seen_expiry_for(end_dt, now)

                            price = extract_unit_price(item)
                            if price < 0:
                                continue

                            title = str(item.get("title") or "")
                            if default_excl_re and default_excl_re.search(title):
                                continue
                            if row_excl_re and row_excl_re.search(title):
                                continue

                            if bin_min_price > 0 and price < bin_min_price:
                                counters["bin_too_cheap"] += 1
                                state.mark_seen(item_id, "bin_low_end", exp_iso)
                                continue

                            if bin_require_hit and not BIN_HIT_PATTERN.search(title):
                                counters["bin_no_hit"] += 1
                                state.mark_seen(item_id, "bin_no_hit", exp_iso)
                                continue

                            ml_route = ml_gate.score_and_route(
                                {
                                    "item_id": item_id,
                                    "title": title,
                                    "price": price,
                                    "max_buy": max_buy,
                                    "matched_row": idx,
                                    "channel": "bin",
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
                                        "channel": "bin",
                                        "title": title,
                                        "price": price,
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
                            if (
                                ml_gate.cfg.mode == "active"
                                and ml_route["decision"] == "send_now"
                                and not ai_criteria
                            ):
                                matched, reason, used_ai, ai_verdict = True, "ml_send_now", False, None
                                counters["ml_sent"] += 1
                            else:
                                matched, reason, used_ai, ai_verdict = matches_watchlist_row_detailed(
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
                                        "channel": "bin",
                                        "title": title,
                                        "price": price,
                                        "max_buy": max_buy,
                                        "ml_p_good": ml_route["p_good"],
                                        "ml_decision": ml_route["decision"],
                                        "ai_verdict": ai_verdict,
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
                                        "channel": "bin",
                                        "title": title,
                                        "price": price,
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
                                if reason == "ai_rejected" and ai_seen_key:
                                    state.mark_seen(ai_seen_key, "rejected", exp_iso)
                                    counters["ai_rejected"] += 1
                                elif reason == "ai_error" and ai_seen_key:
                                    state.mark_seen(ai_seen_key, "ai_error", exp_iso)
                                    counters["ai_errors"] += 1
                                elif reason == "ai_capped":
                                    counters["ai_capped"] += 1
                                continue

                            shipping, is_est_ship = extract_shipping(item, fallback=ship_fallback)
                            taxable_base = (price + shipping) if tax_on_shipping else price
                            tax = round(taxable_base * tax_rate, 2)
                            total = round(price + shipping + tax, 2)

                            if total > max_buy:
                                counters["bin_over_max"] += 1
                                continue

                            flags: list[str] = ["BIN"]
                            if total < (max_buy * cheap_floor):
                                flags.append("Suspiciously cheap — verify listing")
                            flag = " | ".join(flags)

                            item_url = str(item.get("itemWebUrl") or "")
                            img_obj = item.get("image")
                            image_url = str(img_obj.get("imageUrl") if isinstance(img_obj, dict) else "")

                            if dry_run:
                                state.buffer_dry_run(
                                    [
                                        now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                        "BIN",
                                        end_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if end_dt else "",
                                        title,
                                        price,
                                        shipping,
                                        "yes" if is_est_ship else "no",
                                        tax,
                                        total,
                                        max_buy,
                                        flag,
                                        item_url,
                                    ]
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
                                        max_buy=max_buy,
                                        end_dt=end_dt or (now + timedelta(days=7)),
                                        bid_count=0,
                                        stage=0,
                                        flag=flag,
                                    )
                                    seen_status = "bin_alerted"
                                except Exception as alert_exc:
                                    counters["errors"] += 1
                                    print(
                                        f"WARN bin_alert at {where(alert_exc)}: "
                                        f"{type(alert_exc).__name__}: {alert_exc}"
                                    )
                                    continue

                            state.mark_seen(item_id, seen_status, exp_iso)
                            counters["bin_alerted"] += 1
                        except SafeHttpError as exc:
                            counters["errors"] += 1
                            print(f"WARN bin_item http at {where(exc)}: {exc}")
                            continue
                        except Exception as exc:
                            counters["bad_items"] += 1
                            print(f"WARN bin_item at {where(exc)}: {type(exc).__name__}")
                            if item_id:
                                state.mark_seen(item_id, "bad_item", seen_expiry_for(None, now))
                            continue

            prev_rows = safe_int(state.meta.get("daily_rows_checked"), 0)
            prev_cand = safe_int(state.meta.get("daily_candidates_found"), 0)
            state.set_meta("daily_rows_checked", str(prev_rows + counters["rows_checked"]))
            state.set_meta("daily_candidates_found", str(prev_cand + counters["added"] + counters["bin_alerted"]))

            if not tier_a_aborted_429 and (
                counters["rows_checked"] == 0 or tier_a_row_errors < counters["rows_checked"]
            ):
                state.set_meta("last_tier_a", now.strftime("%Y-%m-%dT%H:%M:%SZ"))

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
                flag = " | ".join(flags)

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
        f"shortlist={len(state.shortlist)} seen={len(state.seen)}"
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


if __name__ == "__main__":
    step_box = {"step": "startup"}
    try:
        sys.exit(run(step_box))
    except SafeHttpError as exc:
        detail = str(exc)
        print(f"FATAL step={step_box['step']} {detail}")
        _notify_fatal(step_box["step"], detail)
        sys.exit(1)
    except Exception as exc:
        detail = type(exc).__name__
        print(f"FATAL step={step_box['step']} {detail}")
        _notify_fatal(step_box["step"], detail)
        sys.exit(1)
