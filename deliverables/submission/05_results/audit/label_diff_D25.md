# Label comparison: censoring at 31 Dec 2026 (before) vs 13 Dec 2026 (after, D-25)

## Lag 1

| | Before | After |
|---|---|---|
| risk rows | 10817 | 10817 |
| rows with known two-year outcome | 9987 | 9987 |
| positive two-year rows | 182 | 182 |
| positive one-year rows | 94 | 94 |
| evaluable rows with truncated two-year window (origin 2025; observed to 13 Dec 2026) | n/a | 804 (known: 799) |
| rows with window beyond 2026 (origin 2026; unknown unless an event occurred) | 800 (known: 6) | 800 (known: 6) |

Rows only before: 0; only after: 0; rows whose y1/y2/known status changed: 0.

## Lag 0

| | Before | After |
|---|---|---|
| risk rows | 10904 | 10904 |
| rows with known two-year outcome | 10875 | 10875 |
| positive two-year rows | 181 | 181 |
| positive one-year rows | 87 | 87 |
| evaluable rows with truncated two-year window (origin 2025; observed to 13 Dec 2026) | n/a | 808 (known: 804) |
| rows with window beyond 2026 (origin 2026; unknown unless an event occurred) | 0 (known: 0) | 0 (known: 0) |

Rows only before: 0; only after: 0; rows whose y1/y2/known status changed: 0.

**Conclusion.** Moving the censoring date from 31 Dec to 13 Dec 2026 changes no label: no verified event falls
between 13 and 31 December 2026, and the two institutions with pending announced events were already unknown.
An intermediate version of the correction wrongly marked origin-2026 rows as known negatives; this comparison
detected it and it was fixed before any reported run (final_audit_report.md).

## Event file

Verified events before: 237; after: 237; unitids added: []; removed: [].
