# credit-risk-cecl-model

A first-principles CECL reserve: PD as a discrete-time hazard, survival as a competing-risk product (default / prepay / attrition), EAD as a rate, LGD from a discounted recovery curve, risk-factor selection by hierarchical clustering — assembled as `LGD × Σ_T S_T · PD_T · EAD_T`.

This repo chooses logistic / hazard regression over XGBoost on purpose. A number that is multiplied into a dollar reserve has to be a probability a reviewer can defend, not a black-box ranker. The sibling `fraud-strategy-model` makes the opposite choice, also on purpose: fraud decisioning lives in a 1.5% tail where ranking plus post-hoc calibration beats a globally linear hazard. Stating why the two repos disagree is the point of having both.

It does not import from `fraud-strategy-model`. There is no shared library and no shared generator. All loan-month data are synthetic; true generating hazards are documented in `data/README.md`.

## What is actually proven

CI runs `ruff` and the tests in `tests/`. Those tests are the claim:

| Test | Claim |
|---|---|
| `test_survival_identity.py` | At most one exit flag per row. Zero-covariate logit hazard reproduces the KM / life-table hazard. `S_T × PD_T` never exceeds 1, nor does the cumulative default CIF. |
| `test_ead_is_rate.py` | EAD is a bounded rate. A dollar vector is rejected. |
| `test_identity_assembly.py` | Downside EL > baseline EL. Raising the downside weight raises the weighted reserve. Dropping prepay from survival overstates prime EL. |

"Production-ready" is not a claim this README makes.

## Quick start

```bash
python -m pip install -r requirements.txt
pytest -q
python -m src.pipeline
python notebooks/generate_graphs.py
python workbook/build_workbook.py
```

`python -m src.pipeline` writes `artifacts/tables/` (KM, LGD, assembly, waterfall, dendrogram inputs) and `artifacts/figures/dendrogram.png`. Graphs regenerate from the same synthetic panel.

## Layout

```
data/generate_synthetic_panel.py     loan-month panel + recovery cashflows
src/survival/kaplan_meier.py         life-table hazard by MOB × segment
src/survival/discrete_hazard.py      logit hazard via IRLS; zero-covariate = KM
src/ead/rate_model.py                EAD as exposure / current_balance
src/lgd/recovery_curve.py            marginal recoveries, discounted, cost-netted
src/segmentation/hierarchical_clustering.py
src/scenario/macro_overlay.py        baseline / downside / stagflation + reversion
src/cecl/identity.py                 LGD × Σ S_T·PD_T·EAD_T
workbook/unit_economics_workbook.xlsx
```

The identity everything else has to stay consistent with lives in `src/cecl/identity.py`.

## Workbook

`workbook/README.md` is the bridge: breakeven CAC and contribution margin take the CECL *rate* from the identity, not a second loss model. Sheet titles, headers, and cells are generic marketplace-lending language.

## Design notes

- EAD is always a rate. If a function starts returning dollars for EAD, that is a bug.
- Survival is a competing-risk product. A single default hazard curve is the mistake the prime segment would hide.
- IRLS is written out in `METHODOLOGY.md`. The GLM call is the implementation of that update, not a substitute for it.
