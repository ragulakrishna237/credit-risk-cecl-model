# Synthetic loan-month panel

The generator is the only data source in this repo. There is no real loan
tape, no real portfolio parameter, and no proprietary segmentation cut.

## True generating hazards

Monthly **cause-specific** hazards at the seasoning peak (MOB 7), baseline
macro. Seasoning (hump at MOB 7) and the scenario macro multiply these.
See `TRUE_HAZARDS` and `_seasoning` / `_macro_level` in
`generate_synthetic_panel.py`.

| Segment | FICO | Share | Default | Prepay | Attrition |
|---|---|---|---|---|---|
| prime | 720–850 | 40% | 0.18%/mo | 2.80%/mo | 0.70%/mo |
| near_prime | 660–719 | 35% | 0.48%/mo | 1.80%/mo | 1.00%/mo |
| subprime | 500–659 | 25% | 1.20%/mo | 1.00%/mo | 1.20%/mo |

These are **conditional** monthly rates among loans still on book, not
lifetime PDs. Lifetime EL that ignored prepayment would apply the default
hazard to a book that, in the prime segment especially, is already leaving
through prepay — that is the named mistake this repo is built to avoid.

## Competing-risk construction

Each loan-month draws one of {default, prepay, attrition, survive} from a
four-way discrete distribution whose first three probabilities are the
hazards above (rescaled if they would sum past 0.45). At most one exit
flag equals 1. After an exit the loan produces no further rows.

## Macro paths

`baseline` (factor 0), `downside` (peaks at 0.85), `stagflation` (peaks at
0.55). After month 24 (the stand-in reasonable-and-supportable window)
the factor reverts exponentially toward 0.

## Recoveries

`generate_recovery_cashflows` writes a 24-month marginal recovery curve
per charge-off, with incomplete cohorts (`observed=0` in the tail) so LGD
has something to extrapolate.

## Accept check

```python
from data.generate_synthetic_panel import generate_panel
p = generate_panel(n_loans=450, seed=42)
assert p[["flag_default","flag_prepay","flag_attrition"]].sum(axis=1).max() <= 1
```

Realized exit rates should sit within simulation noise of the table above
after seasoning is taken into account; `tests/test_survival_identity.py`
checks the mutually-exclusive flag and the KM identity.
