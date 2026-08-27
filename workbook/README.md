# Unit-economics workbook ↔ CECL identity

`unit_economics_workbook.xlsx` is a 16-tab generic marketplace-lending
workbook. It is not a platform model and it does not carry an issuer or
product name.

Yellow cells on **Assumptions** are the only typed inputs. Everything else
is a formula. **Checks** is the audit tab: every row must read `OK`. If a
rename pass ever reintroduces a `#REF!` or a `BREAK` flag, that is a
regression — the original file had several of those, and they are not
allowed back in.

## How the tabs map onto this repo

The Python model estimates three objects on a synthetic loan-month panel:

| Object | Python | Workbook tab | Role in the identity |
|---|---|---|---|
| PD_T | `src/survival/discrete_hazard.py` — logit hazard, IRLS | **PD** (and the seasoning hump on **Vintage**) | Cause-specific default hazard at month T |
| S_T | `src/cecl/identity.py` — competing-risk product | **Vintage** column `S_prime` | Survival to the start of T, with prepay and attrition in the product |
| EAD_T | `src/ead/rate_model.py` — a **rate** | **EAD** | `exposure / current_balance`, bounded, never a dollar figure |
| LGD | `src/lgd/recovery_curve.py` | **LGD** | 1 − PV(recoveries − collection costs) / charge-off balance |

**CECLReserve** assembles `LGD × Σ_T S_T · PD_T · EAD_T`, then weights
baseline / downside / stagflation. `CECLReserve!B48` is the book-level
expected-loss *rate*. **UnitEconomics** and **ContributionMargin** multiply
that rate by funded dollars — that is the only place dollars appear, and
it is not called EAD.

## Breakeven CAC and contribution margin

A credit-risk model that stops at a reserve number has not met the
business. **CACBreakeven** asks how many months of coupon (and how many
funded accounts) it takes to recover fully-loaded acquisition cost, *after*
the CECL rate has been taken out. **ContributionMargin** is that same
identity at cohort scale: fee + expected interest − servicing − CECL − CAC.

If contribution after CAC is negative, originating the cohort at the
stated coupon is a value-destroying use of the marketing budget. That is
the sentence this workbook exists to make, and it is why the reserve rate
from the Python identity is an input to unit economics rather than a
separate appendix.

## Scenarios

**Scenarios** draws the same baseline / downside / stagflation paths the
Python overlay uses, including reversion after the reasonable-and-supportable
window (`Assumptions!B19`). Changing only the three weights on Assumptions
moves `CECLReserve!B48` the way the tests in `tests/test_identity_assembly.py`
require: more downside weight, higher reserve.

## Rebuild

```bash
python workbook/build_workbook.py
```
