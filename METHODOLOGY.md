# Methodology

This is the T11 derivation for the discrete-time default hazard, written
the way I would walk it on a whiteboard. statsmodels GLM is the
implementation. It is not the explanation.

## The observation is a Bernoulli, not a duration

A loan still on book at month T either defaults that month or it does not.
That is a Bernoulli trial with success probability \(h_T(x)\), the
cause-specific hazard. Prepay and attrition remove the loan from the
at-risk set for T+1; they are not a third value of the default outcome.
The log-likelihood for one account-month is

\[
\ell = y \log h + (1-y)\log(1-h)
\]

which is Bernoulli log-loss. Sum it over the panel. That is the objective.
Accuracy is not. A 1.2% monthly default model that predicts "no default"
on every row is 98.8% accurate and useless as an input to a dollar
reserve.

## Canonical logit

I need \(h \in (0,1)\). The canonical link for the Bernoulli mean in the
exponential family is

\[
\log \frac{h}{1-h} = x^\top \beta, \qquad h = \frac{e^{x^\top\beta}}{1+e^{x^\top\beta}}.
\]

Canonical does two pieces of work. First, the sufficient statistic is
\(x y\), so the score equation is

\[
\sum_i x_i (y_i - h_i(\beta)) = 0
\]

— predicted default counts match observed default counts in the span of
\(x\). That is the property a model risk reviewer is reaching for when
they say "the model is calibrated in-sample on the design matrix." Second,
the Hessian is \(-\sum_i h_i(1-h_i) x_i x_i^\top\), which is negative
definite whenever the design has full rank, so IRLS has a unique
stationary point.

Horizon-varying coefficients are not a different model. They are \(x\)
built as \(z \times \mathbf{1}_{\text{MOB bucket}}\). Segment dummies are
the same idea. The likelihood does not change.

## IRLS is reweighted least squares

Newton-Raphson on the score, with the expected Hessian (Fisher scoring),
is iteratively reweighted least squares. At iterate \(t\):

1. \(\hat h_i^{(t)} = \operatorname{logit}^{-1}(x_i^\top \beta^{(t)})\)
2. working weight \(w_i^{(t)} = \hat h_i^{(t)}(1-\hat h_i^{(t)})\)
3. working response \(z_i^{(t)} = x_i^\top \beta^{(t)} + \dfrac{y_i - \hat h_i^{(t)}}{w_i^{(t)}}\)
4. \(\beta^{(t+1)} = \arg\min_\beta \sum_i w_i^{(t)} (z_i^{(t)} - x_i^\top \beta)^2\)

That is a weighted least-squares problem with known weights. It is why a
GLM call is not a black box: it is WLS on a Taylor expansion of the link
around the current fitted mean. When I set \(x\) to a (segment × MOB)
intercept and nothing else, step 4 returns the cell mean of \(y\), which
is the life-table hazard. The zero-covariate check in
`discrete_hazard.assert_zero_covariate_matches_km` is that statement as
an assertion. If it ever fails, the panel was filtered differently for
KM than for the GLM and the rest of the identity is untrustworthy.

## Why log-loss, not accuracy, when the output is a dollar reserve

CECL does not want a classification. It wants \(h_T\) so it can form

\[
\mathrm{EL} = \mathrm{LGD} \sum_T S_T \, h_T^{\text{default}} \, \mathrm{EAD}_T.
\]

\(S_T\) is the competing-risk survival, \(\prod_{k<T}(1-h_k^d-h_k^p-h_k^a)\).
EAD is a rate. The product is a rate. A proper scoring rule is a loss
whose unique minimizer is the true probability. Bernoulli log-loss is
proper (it is the negative log likelihood of the true model). Accuracy,
F1, and a default/non-default threshold are not. Using them to train a
number that will be multiplied by LGD and EAD and summed into a reserve
is a category error: you optimized a 0-1 decision and then treated the
score as if it were \(h_T\).

That is also why this repo uses logistic / hazard regression rather than
XGBoost. The sibling fraud repo makes the opposite choice, on purpose.
Fraud decisioning needs ranking in a 1.5% tail and can calibrate after
the fact. A CECL hazard has to be a probability on an account-month so
that \(\sum S_T h_T \le 1\) and so that a reviewer can read
\(\partial h / \partial \text{FICO}\) off a coefficient. Black-box
accuracy is the wrong axis.

## Competing risk is not optional colour

If I drop prepay from \(S_T\) I apply the default hazard to a prime book
that is already leaving. Lifetime EL goes up on exactly the high-FICO,
fast-payoff segment where the overstatement is largest. That is a named
mistake in this repo, with a test. The identity keeps three hazards, not
one.
