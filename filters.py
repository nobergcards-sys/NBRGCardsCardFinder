import hashlib
import json
import re
import time
import requests

GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

ALLOWED_REASONS = {
    "",
    "overpriced",
    "base",
    "bad_player",
    "damaged_or_low_grade",
    "sticker_or_non_card",
    "wrong_set_or_parallel",
    "other",
}

REASON_INSTRUCTION = (
    "Return ONLY valid JSON: "
    '{"match": true, "reason": ""} or '
    '{"match": false, "reason": "<one_of_allowed_reasons>"}. '
    "Allowed reasons when match is false: "
    "overpriced, base, bad_player, damaged_or_low_grade, "
    "sticker_or_non_card, wrong_set_or_parallel, other. "
    'Use "" for reason when match is true.'
)


def normalize_reason(raw_reason, match: bool) -> str:
    if match:
        return ""
    cleaned = re.sub(r"\s+", "_", str(raw_reason or "").strip().lower())
    if cleaned == "":
        return ""
    return cleaned if cleaned in ALLOWED_REASONS else "other"


def _boundary_pattern(term: str) -> str:
    """Use \\b on word-char edges and no boundary on symbols (e.g. '/99', 'rp.')."""
    esc = re.escape(term)
    left = r"\b" if (term[0].isalnum() or term[0] == "_") else ""
    right = r"\b" if (term[-1].isalnum() or term[-1] == "_") else ""
    return f"{left}{esc}{right}"


def compile_exclusion_pattern(words: list[str]) -> re.Pattern | None:
    """Compile a single boundary-aware regex for exclusion terms."""
    cleaned = [w.strip() for w in words if w and w.strip()]
    if not cleaned:
        return None
    joined = "|".join(_boundary_pattern(w) for w in cleaned)
    return re.compile(rf"(?:{joined})", flags=re.IGNORECASE)


def has_required_tokens(title: str, required_tokens: str) -> bool:
    """Every comma-separated token must appear as a bounded term in the title."""
    tokens = [t.strip() for t in (required_tokens or "").split(",") if t.strip()]
    if not tokens:
        return True
    for tok in tokens:
        if not re.search(_boundary_pattern(tok), title, flags=re.IGNORECASE):
            return False
    return True


def criteria_hash(ai_criteria: str) -> str:
    """Short stable hash so AI verdicts are cached per-criteria, not globally across rows."""
    normalized = " ".join(ai_criteria.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]


def _extract_response_text(payload: dict) -> str:
    candidates = payload.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [
        p["text"]
        for p in parts
        if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)
    ]
    return "\n".join(texts).strip()


def _ask_gemini_detailed(
    title: str,
    ai_criteria: str,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
) -> tuple[bool | None, str]:
    """Return (match_or_None, normalized_reason)."""
    prompt = (
        "You are a strict trading card listing classifier.\n"
        f"Target criteria: {ai_criteria}\n"
        f"eBay listing title: {title}\n"
        "Does this listing clearly match the target criteria?\n"
        f"{REASON_INSTRUCTION}"
    )
    url = GEMINI_ENDPOINT.format(model=model)
    for attempt in range(1, 3):
        try:
            resp = requests.post(
                url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.0,
                    },
                },
                timeout=15,
            )
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(2)
                continue
            if not resp.ok:
                return None, ""
            text = _extract_response_text(resp.json())
            if not text:
                return None, ""
            data = json.loads(text)
            if isinstance(data, dict) and isinstance(data.get("match"), bool):
                match = data["match"]
                reason = normalize_reason(data.get("reason", ""), match)
                return match, reason
            return None, ""
        except Exception:
            if attempt < 2:
                time.sleep(2)
                continue
            return None, ""
    return None, ""


def _ask_gemini(
    title: str,
    ai_criteria: str,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
) -> bool | None:
    """Return True (match), False (reject), or None (error)."""
    match, _ = _ask_gemini_detailed(title, ai_criteria, api_key, model)
    return match


def matches_watchlist_row_with_reason(
    title: str,
    required_tokens: str,
    compiled_regex: re.Pattern | None,
    ai_criteria: str,
    gemini_api_key: str,
    gemini_model: str,
    allow_gemini: bool,
    skip_gemini_cached: bool = False,
) -> tuple[bool, str, bool, bool | None, str]:
    """
    Return (is_match, route_reason, used_gemini, ai_verdict, rejection_reason).
    """
    if not has_required_tokens(title, required_tokens):
        return False, "token_miss", False, None, ""

    criteria = (ai_criteria or "").strip()

    # required_regex must match; ai_criteria (if any) then has to agree.
    if compiled_regex is not None and not compiled_regex.search(title):
        return False, "regex_miss", False, None, ""
    if not criteria:
        return True, "regex", False, None, ""

    if gemini_api_key:
        if skip_gemini_cached:
            return False, "ai_cached", False, None, ""
        if not allow_gemini:
            return False, "ai_capped", False, None, ""
        verdict, reason = _ask_gemini_detailed(title, criteria, gemini_api_key, gemini_model)
        if verdict is True:
            return True, "ai", True, True, ""
        if verdict is False:
            return False, "ai_rejected", True, False, reason
        return False, "ai_error", True, None, ""

    # No Gemini key: a regex hit still passes, but is labelled as unchecked.
    return compiled_regex is not None, "ai_unchecked", False, None, ""


def matches_watchlist_row_detailed(
    title: str,
    required_tokens: str,
    compiled_regex: re.Pattern | None,
    ai_criteria: str,
    gemini_api_key: str,
    gemini_model: str,
    allow_gemini: bool,
    skip_gemini_cached: bool = False,
) -> tuple[bool, str, bool, bool | None]:
    """
    Return (is_match, reason, used_gemini, ai_verdict).
    ai_verdict is True/False when Gemini returned a verdict, else None.
    """
    matched, reason, used_ai, verdict, _ = matches_watchlist_row_with_reason(
        title=title,
        required_tokens=required_tokens,
        compiled_regex=compiled_regex,
        ai_criteria=ai_criteria,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        allow_gemini=allow_gemini,
        skip_gemini_cached=skip_gemini_cached,
    )
    return matched, reason, used_ai, verdict


def matches_watchlist_row(
    title: str,
    required_tokens: str,
    compiled_regex: re.Pattern | None,
    ai_criteria: str,
    gemini_api_key: str,
    gemini_model: str,
    allow_gemini: bool,
    skip_gemini_cached: bool = False,
) -> tuple[bool, str, bool]:
    matched, reason, used_ai, _ = matches_watchlist_row_detailed(
        title=title,
        required_tokens=required_tokens,
        compiled_regex=compiled_regex,
        ai_criteria=ai_criteria,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        allow_gemini=allow_gemini,
        skip_gemini_cached=skip_gemini_cached,
    )
    return matched, reason, used_ai
