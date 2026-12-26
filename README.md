# NBRGCardsCardFinder

## Setup after this update
1. In the **Watchlist** tab add two headers after `category_id`: `market_value`, `bin_every_min`.
2. `market_value` = what the card really sells for (from your sales). Blank = the bot estimates from asking prices, and says so in the alert.
3. `bin_every_min` = `5` on your ~8 best rows, blank (60) on the rest.
4. `max_buy` is the most you will pay **including shipping and tax**. It may be left blank if `market_value` is set.

## Run it (pick one, both free)
**A. A computer or Raspberry Pi that stays on (simplest, most punctual)**

    pip install -r requirements.txt
    # set the same environment variables the workflow uses
    python main.py --loop        # checks every 120s (LOOP_SECONDS)

**B. GitHub Actions on a public repo** (private repos get 2,000 free minutes a month, too few for this)
- Check no keys were ever committed before making the repo public.
- Use `.github/workflows/card-finder.yml`. Disable any older workflow so two don't run together.
- On cron-job.org, every 5 minutes, send `POST https://api.github.com/repos/OWNER/REPO/actions/workflows/card-finder.yml/dispatches`
  with headers `Authorization: Bearer <token>`, `Accept: application/vnd.github+json`, and body `{"ref":"main"}`.
  Use a fine-grained token limited to this repo with Actions: read and write.

Use only one of A or B.

## Deal rule
net = value x (1 - FEE_RATE) - FEE_FIXED - SELL_SHIP_COST

Alerts only when the landed total is within max_buy AND leaves at least MIN_PROFIT and MIN_ROI.

| Setting | Default |
|---|---|
| FEE_RATE / FEE_FIXED / SELL_SHIP_COST | 0.16 / 0.40 / 0 |
| MIN_PROFIT / MIN_ROI | 4 / 0.35 |
| DEALS_ONLY (skip rows with no value) | false |
| USE_ASKING_ESTIMATE / MIN_ASKING_COMPS | true / 5 |
| BIN_INTERVAL_MINUTES | 60 |
| BIN_ACTIVE_HOURS_ET | 7-1 |
| TIER_A_INTERVAL_MINUTES (auction discovery) | 80 |
| DAILY_CALL_BUDGET (searches stop here) | 4500 |
| DAILY_CALL_LIMIT (final auction checks stop here) | 4950 |

## eBay call budget (70 rows)
8 rows every 5 min (1,728) + 62 rows every 60 min (1,116) over 18h, auctions (1,260),
market checks (about 70): about 4,170 a day plus final auction checks.
eBay's default limit is 5,000; its free Application Growth Check can raise it.

Asking-price estimates are skipped for rows whose listings vary widely in price.

## ML gate
Word hashing changed, so delete the old `models/tier_a_gate.json` and retrain.
In ML_Feedback, add headers `manual_override` (N1) and `reason` (O1) if missing.

## Behavior change
`required_regex` must now match, and `ai_criteria` must also agree.
Before, a regex match skipped the AI check completely.
The AI reads titles only, not photos.
