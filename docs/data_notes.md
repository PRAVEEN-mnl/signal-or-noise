# Data notes

**Source:** public Binance USDⓈ-M futures API, `BTCUSDT` (`/fapi/v1/fundingRate` and
`/fapi/v1/klines`, 8h candles). No account needed.

**Final dataset:** 2021-01-01 00:00 to 2026-10-31 16:00 UTC, 6,390 rows. No missing 8h slots,
duplicates or missing values. SHA-256 of the table written as CSV starts `62a42aaf6168946e`
(printed by notebook 1; it can also change if the CSV formatting of a library version changes).

**Timestamp convention:** a row labelled t holds values known at t: the funding rate settled
at t, and the close of the candle that ended at t.

## Issue 1: funding rows silently dropped
- **Found:** the first download had 3,442 rows although both raw feeds had 6,468 (period then:
  2021-01-01 to 2026-11-26). 46.8% were lost with no warning.
- **Cause:** funding timestamps are often a few milliseconds after the hour (up to 47 ms),
  while candle times are exact. The tables were joined on exact equality.
- **Why it mattered:** `shift(1)` means "previous row", so after gaps the "previous funding
  rate" could be days old. The loss was uneven: only 376 of 1,095 rows survived in 2021, and
  that year's mean was about 16% too high. The overall mean barely moved (0.00975% against
  0.00970% per 8h), so a check of the overall mean alone would have missed it.
- **Fix:** round funding times to the nearest hour. **Raise an error** if any is more than 1
  second off, or if two rows round to the same hour. The join logs unmatched rows on both
  sides every time.
- **Result:** 6,390 matched, 0 unmatched on either side.

## Issue 2: prices labelled with a time before they were known
- **Found:** Binance labels a candle by its **open** time. The close joined to time t was the
  price 8 hours **after** t.
- **Why it mattered:** look-ahead. No earlier result used the price, and the current strategy
  still does not, but any later basis or price-based signal would have seen the future.
- **Fix:** label each candle by its close time (open time + 8h). One extra candle is requested
  before the start, so the first row has a price.

## Issue 3: unfinished last candle
- **Found:** a download made at 21:00 UTC included the candle that had opened at 16:00. Its
  "close" was just the latest price.
- **Fix:** drop any candle whose close time is later than the download time. With a past end
  date this cannot occur, but the rule stays as a safeguard.

## Issue 4: moving end date and stale cache
- **Found:** the default end was "now", so each fresh download covered a different period.
  The cache file `..._now.parquet` was then reused for ever, which would also have kept the
  faulty data in use after a code fix.
- **Fix:** fixed, inclusive end date **2026-10-31** (the whole UTC day), written into the cache
  file name. Downloading a period that has not finished is refused. The old cache was deleted.
- **Remaining limit:** the cache name records symbol and dates, not the code version. After
  changing the loading code, delete `data/raw/*.parquet`.

## Related fixes (not data)
- **The look-ahead test did not catch look-ahead.** It changed only the final value and
  compared earlier positions, so a signal using the current period's funding passed it. The
  new test overwrites funding from several times t onwards and requires positions up to and
  including t to stay the same. The suite also checks that this test **fails** for three
  leaky signals.
- `data/raw/.gitkeep` was excluded by `.gitignore`; it is now tracked.

## Features of the data that were kept as they are
- **No outlier removal.** The range is -0.119% to +0.249% per 8h. The five highest values are
  from January and February 2021; the two lowest are from the FTX collapse (November 2022).
  They have not been checked against a second source.
- **30.5% of values are exactly 0.01%.** This is consistent with the default interest
  component in Binance's [funding formula](https://www.binance.com/en/support/faq/360033525031),
  which applies when the premium is small. Read that as an explanation, not a verified
  row-by-row fact. A threshold of exactly 0.01% with a strict `>` excludes all of them.
- **Strong autocorrelation** (0.84 at lag 1), so the 6,390 rows carry far less independent
  information than their number suggests. See notebooks 1 and 3.
- **Not collected:** spot prices. Basis risk is therefore not modelled.
- **Not verified:** whether Binance ever revises its history, and the values against any
  independent provider.
