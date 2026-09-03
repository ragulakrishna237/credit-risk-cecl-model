# credit-risk-cecl-model

A first-principles CECL reserve: PD as a discrete-time hazard, survival as a competing-risk product (default / prepay / attrition), EAD as a rate, LGD from a discounted recovery curve, risk-factor selection by hierarchical clustering — assembled as `LGD × Σ_T S_T · PD_T · EAD_T`.

This repo chooses logistic / hazard regression over XGBoost on purpose. A number that is multiplied into a dollar reserve has to be a probability a reviewer can defend, not a black-box ranker. The sibling `fraud-strategy-model` makes the opposite choice, also on purpose: fraud decisioning lives in a 1.5% tail where ranking plus post-hoc calibration beats a globally linear hazard. Stating why the two repos disagree is the point of having both.

It does not import from `fraud-strategy-model`. There is no shared library and no shared generator. All loan-month data are synthetic; true generating hazards are documented in `data/README.md`.

The achievement is not a single point estimate. The reserve responds to macro stress in the expected order (downside > stagflation > baseline), and dropping prepayment from survival **provably** overstates EL on prime — that is the claim.

## What is actually proven

CI runs `ruff` and the tests in `tests/`. Those tests are the claim:

| Test | Claim |
|---|---|
| `test_survival_identity.py` | At most one exit flag per row. Zero-covariate logit hazard reproduces the KM / life-table hazard. `S_T × PD_T` never exceeds 1, nor does the cumulative default CIF. |
| `test_ead_is_rate.py` | EAD is a bounded rate. A dollar vector is rejected. |
| `test_identity_assembly.py` | Downside EL > baseline EL. Raising the downside weight raises the weighted reserve. Dropping prepay from survival overstates prime EL. |
| `test_vif_is_sane.py` | On the published n=350/seed=42 panel, VIF before and after WOE stays under 5 once `fico_change` replaces `fico_orig`. The 1e8 floor is a bug, not a result. |

"Production-ready" is not a claim this README makes.

## 10-step build

1. Generate a seeded loan-month panel with mutually exclusive default / prepay / attrition exits (`data/generate_synthetic_panel.py`). True hazards are documented so later phases can be checked against a known answer.
2. Estimate a Kaplan–Meier / life-table baseline hazard by months-on-book × segment (`src/survival/kaplan_meier.py`).
3. Fit a discrete-time logit hazard with IRLS (`src/survival/discrete_hazard.py`). Zero covariates must reproduce the KM hazard cell-for-cell.
4. Keep three cause-specific hazards. Survival to month T is the competing-risk product, not a default-only curve.
5. Model EAD as `exposure / current_balance` — a bounded **rate**, never a dollar figure.
6. Build LGD from a discounted, cost-netted marginal recovery curve, with tail extrapolation for incomplete cohorts.
7. Prescreen candidate risk factors by IV / stability, cluster, and pick one representative per cluster.
8. Overlay baseline / downside / stagflation macro paths, including reversion after the reasonable-and-supportable window.
9. Assemble `LGD × Σ_T S_T · PD_T · EAD_T` per scenario and weight into a single reserve rate.
10. Bridge that rate into the generic unit-economics workbook (breakeven CAC / contribution margin).

## Quick start

```bash
python -m pip install -r requirements.txt
pytest -q
python -m src.pipeline --n 350 --seed 42
python notebooks/generate_graphs.py --n 350 --seed 42
python workbook/build_workbook.py
```

`--n 350 --seed 42` is the published run. Changing either moves the reserve a little; that is simulation noise, not a different model.

## Results

Run: `python -m src.pipeline --n 350 --seed 42` (seed pinned for reproducibility)

| Scenario | EL rate |
|---|---|
| Baseline | 9.9% |
| Downside | 18.2% |
| Stagflation | 14.6% |
| Weighted reserve | 13.5% |

Portfolio LGD on this draw is ~69% (unsecured, discounted, cost-netted). The dendrogram picks one representative each from FICO, balance/limit, utilization, and macro.

![Reserve by scenario](artifacts/figures/reserve_waterfall.png)

*Reserve by scenario (grouped bars, not a bridge-style waterfall). Downside sits above baseline; the last bar is the weight-averaged number that goes to unit economics.*

![KM survival by segment](artifacts/figures/km_by_segment.png)

*Prime's competing-risk survival falls faster than subprime after ~month 15 because prime borrowers exit via prepayment, not because they default more. That is why S_T keeps prepay in the product.*

![Dendrogram](artifacts/figures/dendrogram.png)

*IV-screened candidates cluster into FICO, balance/limit, and utilization/payment-behavior. One representative per cluster enters the hazard, not the whole correlated block.*

## Layout

```
data/generate_synthetic_panel.py     loan-month panel + recovery cashflows
src/survival/kaplan_meier.py         life-table hazard by MOB × segment
src/survival/discrete_hazard.py      logit hazard via IRLS; zero-covariate = KM
src/survival/score.py                scores a frozen hazard fit under a different macro path; waterfall reuses one model across scenarios
src/ead/rate_model.py                EAD as exposure / current_balance
src/lgd/recovery_curve.py            marginal recoveries, discounted, cost-netted
src/segmentation/hierarchical_clustering.py
src/scenario/macro_overlay.py        baseline / downside / stagflation + reversion
src/cecl/identity.py                 LGD × Σ S_T·PD_T·EAD_T
docs/cecl_pipeline_walkthrough.html  interactive twelve-stage pipeline map
workbook/unit_economics_workbook.xlsx
```

The identity everything else has to stay consistent with lives in `src/cecl/identity.py`. An interactive twelve-stage map of that pipeline is in [`docs/cecl_pipeline_walkthrough.html`](docs/cecl_pipeline_walkthrough.html) — open it in a browser and click any box.

## Key results (how to read them)

After `python -m src.pipeline --n 350 --seed 42`, `artifacts/tables/reserve.json` holds the weighted EL rate and `reserve_waterfall.csv` holds the four scenario bars above. Those numbers are properties of the **synthetic** panel; they are not a real book.

The KM chart is competing-risk survival. Reading it as “prime defaults more than subprime” is the mistake this repo is built to prevent. `tests/test_identity_assembly.py` is the proof: dropping prepay from `S_T` overstates prime EL.

The design argument (Bernoulli log-loss, canonical logit, IRLS) is in `METHODOLOGY.md`.

## Workbook

`workbook/README.md` is the bridge: breakeven CAC and contribution margin take the CECL *rate* from the identity, not a second loss model. Sheet titles, headers, and cells are generic marketplace-lending language.

## Design notes

- EAD is always a rate. If a function starts returning dollars for EAD, that is a bug.
- Survival is a competing-risk product. A single default hazard curve is the mistake the prime segment would hide.
- IRLS is written out in `METHODOLOGY.md`. The GLM call is the implementation of that update, not a substitute for it.
