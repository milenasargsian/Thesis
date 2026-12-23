# Attention on the web page: laptops

Model: **WebEyeTrack**, calibrated per person on calib + val dots. 1 participant(s). Hits: inside an element, or within 1.5 cm of one. Samples while the page was scrolling are left out. Means over participants with 95% bootstrap CI.

> **Only 1 participant(s): the tests below need at least 5; the numbers are descriptive only.**

## Data quality

| Phase | Samples | Usable | No gaze | Scrolling | Off screen | On an element | Snapped | Whitespace |
|---|---|---|---|---|---|---|---|---|
| Free viewing | 7210 | 7% | 92% | 1% | 0% | 6% | 2% | 0% |
| Task | 4464 | 11% | 84% | 5% | 0% | 7% | 4% | 0% |

## Interface roles

| Phase | Role | Viewing time | 95% CI | Never looked | First look (s, median) | Visits | Attention per area |
|---|---|---|---|---|---|---|---|
| Free viewing | spec data | 55.3% | – to – | 0% | 8.9 | 25.0 | 1.41 |
| Free viewing | button cta | 18.3% | – to – | 0% | 9.4 | 18.0 | 2.49 |
| Free viewing | heading | 6.7% | – to – | 0% | 1.2 | 14.0 | 0.36 |
| Free viewing | ad promo | 6.2% | – to – | 0% | 2.5 | 7.0 | 1.13 |
| Free viewing | image media | 5.2% | – to – | 0% | 0.1 | 5.0 | 0.45 |
| Free viewing | rating review | 4.4% | – to – | 0% | 4.6 | 9.0 | 0.75 |
| Free viewing | body text | 1.2% | – to – | 0% | 3.5 | 2.0 | 0.59 |
| Free viewing | fine print | 1.2% | – to – | 0% | 11.2 | 4.0 | 0.45 |
| Free viewing | price | 1.2% | – to – | 0% | 7.5 | 4.0 | 0.27 |
| Free viewing | whitespace | 0.4% | – to – | 0% | 2.3 | 1.0 | – |
| Free viewing | form input | 0.0% | – to – | 100% | – | 0.0 | 0.00 |
| Free viewing | navigation | 0.0% | – to – | 100% | – | 0.0 | 0.00 |
| Task | spec data | 35.4% | – to – | 0% | 3.5 | 14.0 | 1.07 |
| Task | body text | 20.0% | – to – | 0% | 0.9 | 14.0 | 2.70 |
| Task | rating review | 14.0% | – to – | 0% | 1.5 | 15.0 | 1.26 |
| Task | ad promo | 7.2% | – to – | 0% | 0.8 | 4.0 | 0.75 |
| Task | form input | 6.4% | – to – | 0% | 34.7 | 8.0 | 0.74 |
| Task | price | 5.6% | – to – | 0% | 0.4 | 12.0 | 2.62 |
| Task | button cta | 4.1% | – to – | 0% | 6.4 | 6.0 | 0.73 |
| Task | heading | 2.5% | – to – | 0% | 1.4 | 9.0 | 0.18 |
| Task | fine print | 2.1% | – to – | 0% | 4.3 | 5.0 | 1.00 |
| Task | whitespace | 1.6% | – to – | 0% | 70.0 | 3.0 | – |
| Task | image media | 1.2% | – to – | 0% | 0.1 | 2.0 | 0.22 |
| Task | navigation | 0.0% | – to – | 100% | – | 0.0 | 0.00 |

*Attention per area*: share of viewing time divided by the share of the visible screen area the role occupied; above 1 = looked at more than its size predicts.

![roles](fig_roles.png)

![attention per area](fig_attention_index.png)

## Free viewing vs task (which roles gain attention when people have a goal)

| Role | Free | Task | Difference | n | p (Holm) |
|---|---|---|---|---|---|
| body text | 1.2% | 20.0% | +18.8% | 1 | – |
| rating review | 4.4% | 14.0% | +9.6% | 1 | – |
| form input | 0.0% | 6.4% | +6.4% | 1 | – |
| price | 1.2% | 5.6% | +4.4% | 1 | – |
| whitespace | 0.4% | 1.6% | +1.3% | 1 | – |
| ad promo | 6.2% | 7.2% | +1.0% | 1 | – |
| fine print | 1.2% | 2.1% | +0.9% | 1 | – |
| navigation | 0.0% | 0.0% | +0.0% | 1 | – |
| image media | 5.2% | 1.2% | -4.0% | 1 | – |
| heading | 6.7% | 2.5% | -4.3% | 1 | – |
| button cta | 18.3% | 4.1% | -14.2% | 1 | – |
| spec data | 55.3% | 35.4% | -19.9% | 1 | – |

*Wilcoxon signed-rank test per role across participants (needs 5 or more), Holm-adjusted.*

## Below the fold

| Phase | Viewing time on content below the first screen | 95% CI |
|---|---|---|
| Free viewing | 41.8% | – to – |
| Task | 67.7% | – to – |

## Options and the choice

| Participant | Chosen | Most viewed | Viewing time per option |
|---|---|---|---|
| p12 | tessera-16 | tessera-16 | aster-14 2%, corvo-pro-15 12%, lumen-air-13 2%, tessera-16 15% |

The most viewed option was the chosen one for **1 of 1** participants (chance 25%; one-sided binomial p = 0.25).

## What people said mattered vs where they looked (task)

Spearman correlation per participant between the questionnaire rating of each attribute and the viewing time on elements about it: median **rho = 0.02** (n = 1; one-sided Wilcoxon rho > 0: p = –).

## Does the result depend on the gaze model?

| Phase | Model | Spearman rho of role ranking vs main model |
|---|---|---|
| Free viewing | UniGaze (b16_joint) | 0.52 |
| Task | UniGaze (b16_joint) | 0.27 |

## LLM labels vs human labels

| Pair | Elements | Agreement | Cohen's kappa |
|---|---|---|---|
| LLM vs human1 | 144 | 78% | 0.73 |
| LLM vs human2 | 144 | 71% | 0.64 |
| human1 vs human2 | 144 | 89% | 0.86 |

## Where people looked on the page

![free](fig_page_free.png) ![task](fig_page_goal.png)
