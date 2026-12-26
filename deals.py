"""Deal math: turn a resale value into a price ceiling and an expected profit."""
import hashlib
import re
import statistics
from dataclasses import dataclass

GRADED_RE = re.compile(r"\b(?:psa|bgs|sgc|cgc)\b", re.IGNORECASE)


@dataclass
class DealConfig:
    fee_rate: float = 0.16       # marketplace fees as a share of the sale price
    fee_fixed: float = 0.40      # per-order fee
    sell_ship_cost: float = 0.0  # postage you pay that the buyer does not cover
    min_profit: float = 4.0
    min_roi: float = 0.35        # 0.35 = 35% return on the landed cost

    def net_resale(self, value: float) -> float:
        return value * (1 - self.fee_rate) - self.fee_fixed - self.sell_ship_cost

    def price_cap(self, max_buy: float, value: float | None) -> float:
        """Highest landed total worth alerting on. max_buy (if set) is still a hard limit."""
        if not value:
            return max_buy
        net = self.net_resale(value)
        ceiling = min(net - self.min_profit, net / (1 + self.min_roi))
        cap = min(max_buy, ceiling) if max_buy > 0 else ceiling
        return round(max(cap, 0.0), 2)

    def evaluate(self, total: float, value: float) -> tuple[float, float]:
        """Return (expected_profit, roi) for buying at this landed total."""
        profit = self.net_resale(value) - total
        return round(profit, 2), (profit / total if total > 0 else 0.0)


def row_key(query: str, tokens: str, regex: str, category_id: str) -> str:
    raw = "|".join((query, tokens, regex, category_id)).lower()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def asking_median(totals: list[float], max_spread: float = 3.0) -> tuple[float, int]:
    """Median asking price, or (0, 0) when prices are too mixed to describe one card."""
    if not totals:
        return 0.0, 0
    if len(totals) >= 4:
        low, _, high = statistics.quantiles(totals, n=4)
        if low <= 0 or high / low > max_spread:
            return 0.0, 0  # broad row: $2 commons mixed with expensive cards
    return round(statistics.median(totals), 2), len(totals)
