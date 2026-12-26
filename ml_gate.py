import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from filters import normalize_reason

SERIAL_RE = re.compile(r"/(\d+)\b")
LOT_RE = re.compile(
    r"\b(?:lot|lots|pick your|you pick|choice|select a|\d+\s*autographs?)\b",
    re.IGNORECASE,
)
AUTO_RE = re.compile(r"\b(?:auto|autograph|au|on-card)\b", re.IGNORECASE)
SLAB_RE = re.compile(r"\b(?:psa|bgs|cgc|sgc|tag|ace)\s*\d*\b", re.IGNORECASE)
NON_HOLO_RE = re.compile(r"\bnon-?\s*holo\b", re.IGNORECASE)
REPRINT_RE = re.compile(
    r"\b(?:reprint|replica|proxy|custom|facsimile|digital|break)\b",
    re.IGNORECASE,
)


@dataclass
class GateConfig:
    mode: str = "active"  # off | shadow | active
    low_thresh: float = 0.18
    high_thresh: float = 0.85
    ai_min_price: float = 18.0
    hold_drops_in_active: bool = False
    model_path: str = "models/tier_a_gate.json"
    feedback_log_path: str = "/tmp/ml_feedback.jsonl"
    lr: float = 0.08
    l2: float = 1e-3
    epochs: int = 12


def extract_features(row: Dict) -> Dict[str, float]:
    title = (row.get("title") or "").strip()
    price = float(row.get("price") or 0.0)
    max_buy = max(float(row.get("max_buy") or 1.0), 0.01)
    matched_row = str(row.get("matched_row") or "unknown")
    channel = str(row.get("channel") or "auction")

    serials = [int(m) for m in SERIAL_RE.findall(title)]
    min_serial = min(serials) if serials else 0

    feats: Dict[str, float] = {
        "bias": 1.0,
        "price_ratio": min(price / max_buy, 2.0),
        "log_price": math.log1p(max(price, 0.0)) / 5.0,
        "is_bin": 1.0 if channel == "bin" else 0.0,
        "has_auto": 1.0 if AUTO_RE.search(title) else 0.0,
        "has_slab": 1.0 if SLAB_RE.search(title) else 0.0,
        "is_low_num": 1.0 if (0 < min_serial <= 99) else 0.0,
        "is_mid_num": 1.0 if (99 < min_serial <= 499) else 0.0,
        "has_lot_signal": 1.0 if LOT_RE.search(title) else 0.0,
        "has_non_holo": 1.0 if NON_HOLO_RE.search(title) else 0.0,
        "has_reprint": 1.0 if REPRINT_RE.search(title) else 0.0,
        f"row:{matched_row}": 1.0,
    }

    tokens = set(re.findall(r"[a-z0-9]+", title.lower()))
    for tok in tokens:
        # hash() is randomized per process; training and live runs must agree
        bucket = hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(bucket, "big") % 256
        key = f"h:{bucket}"
        feats[key] = feats.get(key, 0.0) + 0.25
    return feats


class LogisticGateModel:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights: Dict[str, float] = dict(weights or {})

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def predict_proba(self, feats: Dict[str, float]) -> float:
        z = sum(self.weights.get(k, 0.0) * v for k, v in feats.items())
        return self._sigmoid(z)

    def fit(self, examples: List[Tuple[Dict, int, float]], cfg: GateConfig) -> None:
        for _ in range(cfg.epochs):
            for row, y, w in examples:
                feats = extract_features(row)
                p = self.predict_proba(feats)
                err = (p - y) * w
                for k, v in feats.items():
                    wk = self.weights.get(k, 0.0)
                    grad = err * v + cfg.l2 * wk
                    self.weights[k] = wk - cfg.lr * grad

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.weights, f)

    @classmethod
    def load(cls, path: str) -> "LogisticGateModel":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))


class TierAGate:
    def __init__(self, cfg: GateConfig):
        self.cfg = cfg
        self.model: Optional[LogisticGateModel] = None
        if cfg.mode != "off" and cfg.model_path and os.path.exists(cfg.model_path):
            try:
                self.model = LogisticGateModel.load(cfg.model_path)
            except Exception as exc:
                print(f"WARN ml_gate load failed: {type(exc).__name__}")
                self.model = None

    def score_and_route(self, row: Dict) -> Dict:
        mode = (self.cfg.mode or "off").lower()
        price = float(row.get("price") or 0.0)
        max_buy = float(row.get("max_buy") or 0.0)
        title = row.get("title") or ""

        if mode == "off" or self.model is None:
            return {
                "decision": "send_now",
                "p_good": None,
                "priority": 0.5,
                "reason": "ml_off",
                "mode": mode,
            }

        # Hard-stop only true reprints/proxies; score over-cap cards normally.
        if REPRINT_RE.search(title):
            return {
                "decision": "hold",
                "p_good": 0.0,
                "priority": 0.0,
                "reason": "hard_guardrail",
                "mode": mode,
            }

        p_good = self.model.predict_proba(extract_features(row))
        upside_bonus = max(0.0, (max_buy - price) / max(max_buy, 1.0)) * 0.15
        priority = round(min(1.0, p_good + upside_bonus), 4)

        if max_buy > 0 and price > max_buy:
            decision, reason = "ai_review", "ml_over_cap_review"
        elif price >= self.cfg.ai_min_price:
            decision, reason = "ai_review", "ml_high_cap_review"
        elif p_good >= self.cfg.high_thresh:
            decision, reason = "send_now", "ml_send_high_conf"
        elif p_good <= self.cfg.low_thresh:
            decision, reason = "hold", "ml_hold_low_conf"
        else:
            decision, reason = "ai_review", "ml_tie_breaker"

        return {
            "decision": decision,
            "p_good": round(p_good, 4),
            "priority": priority,
            "reason": reason,
            "mode": mode,
        }

    def build_feedback_row(self, record: Dict, ts_iso: Optional[str] = None) -> List:
        ts = ts_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        label_raw = record.get("label")
        label_val = "" if label_raw is None or label_raw == "" else int(label_raw)
        is_match = label_val == 1
        override_raw = str(record.get("manual_override") or "").strip()
        override_val = override_raw if override_raw in {"0", "1"} else ""
        reason_val = normalize_reason(record.get("reason", ""), match=is_match)

        return [
            ts,
            str(record.get("item_id", "")),
            str(record.get("matched_row", "")),
            str(record.get("channel", "")),
            str(record.get("title", "")),
            record.get("price", ""),
            record.get("max_buy", ""),
            "" if record.get("ml_p_good") is None else record.get("ml_p_good"),
            str(record.get("ml_decision", "")),
            "" if record.get("ai_verdict") is None else str(record.get("ai_verdict")),
            label_val,
            str(record.get("source", "")),
            record.get("weight", ""),
            override_val,  # Col N: manual_override
            reason_val,    # Col O: reason
        ]

    def log_event(self, payload: Dict, sheets_state=None) -> None:
        ts_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record = {"ts": ts_iso, **payload}
        if "reason" in record:
            label_raw = record.get("label")
            is_match = label_raw in (1, "1", True)
            record["reason"] = normalize_reason(record.get("reason", ""), match=is_match)

        path = self.cfg.feedback_log_path
        if path:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            try:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            except Exception as exc:
                print(f"WARN ml_feedback_log: {type(exc).__name__}")

        if sheets_state is not None and hasattr(sheets_state, "buffer_ml_feedback"):
            sheets_state.buffer_ml_feedback(self.build_feedback_row(record, ts_iso=ts_iso))


def _load_labeled_records(path: str, half_life_days: float = 45.0) -> List[Tuple[datetime, Dict, int, float]]:
    now = datetime.now(timezone.utc)
    rows: List[Tuple[datetime, Dict, int, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            label = rec.get("label")
            if label not in (0, 1):
                continue
            ts_raw = rec.get("ts") or ""
            try:
                ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            except ValueError:
                ts = now
            age_days = max((now - ts).total_seconds() / 86400.0, 0.0)
            decay = 0.5 ** (age_days / max(half_life_days, 1.0))
            base_w = float(rec.get("weight", 0.5))
            rows.append((ts, rec, int(label), max(base_w * decay, 0.05)))
    rows.sort(key=lambda x: x[0])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate Tier A ML dispatch gate.")
    parser.add_argument("command", choices=["train", "eval"])
    parser.add_argument("--log", default="/tmp/ml_feedback.jsonl")
    parser.add_argument("--out", default="models/tier_a_gate.json")
    parser.add_argument("--half-life-days", type=float, default=45.0)
    parser.add_argument("--print-errors", action="store_true", help="Print validation misses")
    args = parser.parse_args()

    records = _load_labeled_records(args.log, args.half_life_days)
    if len(records) < 20:
        raise SystemExit(f"Need at least 20 labeled records, found {len(records)}")

    split = int(len(records) * 0.8)
    train_recs = records[:split]
    val_recs = records[split:]

    cfg = GateConfig(model_path=args.out)
    model = LogisticGateModel()
    model.fit([(r, y, w) for _, r, y, w in train_recs], cfg)

    correct = 0
    fn_high_cap = 0
    errors: List[str] = []
    for _, r, y, _ in val_recs:
        p = model.predict_proba(extract_features(r))
        pred = 1 if p >= 0.5 else 0
        if pred == y:
            correct += 1
        else:
            kind = "FP" if pred == 1 else "FN"
            errors.append(
                f"{kind} y={y} p={p:.3f} row={r.get('matched_row')} "
                f"${r.get('price')}/{r.get('max_buy')} src={r.get('source')} | {r.get('title')}"
            )
        if y == 1 and float(r.get("price") or 0.0) >= cfg.ai_min_price and p <= cfg.low_thresh:
            fn_high_cap += 1

    acc = correct / max(len(val_recs), 1)
    print(f"val_n={len(val_recs)} val_acc={acc:.3f} high_cap_fn={fn_high_cap}")

    if args.print_errors and errors:
        print(f"\n--- Validation Misses ({len(errors)}) ---")
        for line in errors:
            print(line)

    if args.command == "train":
        model.save(args.out)
        print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
