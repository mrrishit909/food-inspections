# Which Chicago restaurants should inspectors visit first? (predictive model)

Chicago's health department does about 10,000 routine ("canvass") food inspections a year, and about one in five
fails. This project ranks each upcoming inspection by its risk of failing, using only that place's earlier
inspection history. It then tests the question a manager actually asks: *if we had inspected in risk order, how much
sooner would we have found the failures?* The City's own data team published a model like this in 2014. This is an
independent version on public data, tested on 2024–2026.

Build log: https://mrrishit909.github.io/projects/food-inspections/

## Data

City of Chicago, Food Inspections (data.cityofchicago.org, dataset `4ijn-s7e5`): 163,288 inspections from July 2017
to 30 September 2026, with license number, facility type, risk category, ZIP, date, type, result and violation text.
Not committed. Only aggregates are published; no business names or violation text.

## Steps

| Step | File | What it does |
|---|---|---|
| 1 | `download.py` | the inspections, in pages of 50,000 |
| 2 | `analysis.py` | history features, two models and a rule, time-leak demo, scheduling test |
| 3 | `charts.py` | leak demo, gains curve, importance, failure rate by risk tenth |
| 4 | `check.py` | a slow loop recomputes 400 histories from earlier rows only; AUCs reproduce; two evaluation paths agree |

## Building features without peeking at the future

Each feature comes from the same license's inspections strictly *before* the inspection date:
- the number of past inspections and fails;
- the share of past inspections failed, and the share passed with conditions;
- the average number of violations;
- the violations and result last time;
- days since the last inspection and the last routine visit;
- complaint visits in the past year and years in the data.

The rest describe the place: city risk category, facility type, ZIP and month.

**The leak demo:** a place's *lifetime* fail share, computed over all its inspections, including this one and later
ones, scores AUC **0.812**. That's a large but fake gain, because at scheduling time those results don't exist yet.

## Results (test: 21,759 routine inspections, Jan 2024 – Sep 2026, 22.7% failed)

Training uses 34,594 inspections from 2019–2023 (25.3% failed). July 2017 to December 2018 is used only as history.

| Model | AUC | PR-AUC | Riskiest 20%: fail rate | Share of all failures |
|---|---:|---:|---:|---:|
| Logistic regression | **0.612** | **0.305** | **32.4%** | **28.5%** |
| Gradient boosting | 0.608 | 0.297 | 31.8% | 28.1% |
| Rule: failed last time, then high risk | 0.539 | 0.253 | 27.8% | 24.5% |
| Lifetime fail share (peeks at the future) | 0.812 | 0.527 | – | – |

The signal is modest, and gradient boosting adds nothing over logistic regression. The riskiest tenth still failed
**34%** of the time against **11%** for the safest tenth. What predicts best is a place's track record, its average
violations per past inspection. Its last result alone matters little, because a failed routine visit is usually
followed by a re-inspection, which then counts as the last result. Gradient boosting's probabilities run high in 2024–26
(53% predicted vs 34% actual in the top tenth), so the model is used to *rank*, not as probabilities.

**Scheduling test.** Within each two-month window, keep the real inspection dates but hand them out in risk order:

| Order | Failures found in the first half of the window | Average days into the window |
|---|---:|---:|
| Actual order | 50.1% | 29.4 |
| Risk order (logistic regression) | **61.9%** | **24.3** (5.1 days sooner) |
| Risk order (gradient boosting) | 62.3% | 24.5 (4.9 days sooner) |
| Simple rule | 53.4% | 27.7 (1.7 days sooner) |
| Random order (20 shuffles) | 49.9% | 29.4 (no change) |

Across 4,940 test-period failures, that's about five days less exposure per failing kitchen, without one extra
inspector. A weak model can still be operationally useful.

## Not done

- No inspector assignment, weather, or nearby complaints and sanitation requests: the City's model used several of
  these; the inspector field isn't in the public data.
- No check of whether risk ordering concentrates visits in some neighbourhoods. That should come before any real use.
- Re-inspections and complaint visits are not reordered (only routine visits are schedulable).

## Run it

```
python3 -m venv venv && ./venv/bin/pip install pandas numpy scikit-learn matplotlib scipy
./venv/bin/python download.py && ./venv/bin/python analysis.py && ./venv/bin/python charts.py && ./venv/bin/python check.py
```
