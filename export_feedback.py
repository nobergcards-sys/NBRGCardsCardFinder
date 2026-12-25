import json
import os
from sheets_state import SheetsState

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


def _to_float(val, default=0.0):
    try:
        return float(str(val).replace("$", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def _normalize_reason(raw_reason, label: int) -> str:
    if label == 1:
        return ""
    r = str(raw_reason or "").strip().lower().replace(" ", "_")
    if r == "":
        return ""
    return r if r in ALLOWED_REASONS else "other"


def _get_ml_feedback_ws(state: SheetsState):
    if hasattr(state, "tabs") and isinstance(state.tabs, dict) and "ML_Feedback" in state.tabs:
        return state.tabs["ML_Feedback"]
    if hasattr(state, "spreadsheet"):
        return state.spreadsheet.worksheet("ML_Feedback")
    if hasattr(state, "sh"):
        return state.sh.worksheet("ML_Feedback")
    raise RuntimeError("Could not locate ML_Feedback worksheet on SheetsState")


def main() -> None:
    sheet_id = os.environ["GOOGLE_SHEET_ID"]
    sa_json = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]
    out_path = os.environ.get("ML_FEEDBACK_LOG_PATH", "/tmp/ml_feedback.jsonl")

    state = SheetsState(sheet_id, sa_json)
    ws = _get_ml_feedback_ws(state)
    values = ws.get_all_values()
    if not values or len(values) < 2:
        print("No rows in ML_Feedback yet.")
        return

    headers = [h.strip() for h in values[0]]
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    deduped: dict[str, dict] = {}
    no_id_rows: list[dict] = []
    raw_count = 0
    overridden = 0

    for raw in values[1:]:
        row = {headers[i]: (raw[i] if i < len(raw) else "") for i in range(len(headers))}

        # Column N (index 13): manual_override
        override_raw = str(row.get("manual_override", "")).strip()
        if override_raw == "" and len(raw) > 13:
            override_raw = str(raw[13]).strip()

        if override_raw in ("0", "1"):
            label = int(override_raw)
            source = "manual_override"
            weight = 1.0
            overridden += 1
        else:
            label_raw = str(row.get("label", "")).strip()
            if label_raw not in ("0", "1"):
                continue
            label = int(label_raw)
            source = str(row.get("source", "")).strip()
            weight = _to_float(row.get("weight"), 0.5)

        # Column O (index 14): reason (optional — blank is fine)
        reason_raw = str(row.get("reason", "")).strip()
        if reason_raw == "" and len(raw) > 14:
            reason_raw = str(raw[14]).strip()
        reason = _normalize_reason(reason_raw, label)

        p_raw = str(row.get("ml_p_good", "")).strip()
        rec = {
            "ts": str(row.get("ts", "")).strip(),
            "item_id": str(row.get("item_id", "")).strip(),
            "matched_row": str(row.get("matched_row", "")).strip(),
            "channel": str(row.get("channel", "")).strip(),
            "title": str(row.get("title", "")).strip(),
            "price": _to_float(row.get("price"), 0.0),
            "max_buy": _to_float(row.get("max_buy"), 1.0),
            "ml_p_good": _to_float(p_raw, 0.0) if p_raw != "" else None,
            "ml_decision": str(row.get("ml_decision", "")).strip(),
            "ai_verdict": str(row.get("ai_verdict", "")).strip(),
            "label": label,
            "source": source,
            "weight": weight,
            "reason": reason,
        }
        raw_count += 1

        # Deduplicate by item_id, keeping the latest ts
        item_id = rec["item_id"]
        if item_id:
            prev = deduped.get(item_id)
            if prev is None or rec["ts"] >= prev["ts"]:
                deduped[item_id] = rec
        else:
            no_id_rows.append(rec)

    final_rows = list(deduped.values()) + no_id_rows
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in final_rows:
            f.write(json.dumps(rec) + "\n")

    print(
        f"Exported {len(final_rows)} unique labeled rows "
        f"(from {raw_count} total, {overridden} manual overrides) to {out_path}"
    )


if __name__ == "__main__":
    main()
