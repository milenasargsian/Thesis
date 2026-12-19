# Attention on the web page: laptops

Model: **UniGaze (b16_joint)**, calibrated per person on calib + val dots. 11 participant(s). Hits: inside an element, or within 0.0 cm of one. Samples while the page was scrolling are left out. Means over participants with 95% bootstrap CI.

## Data quality

| Phase | Samples | Usable | No gaze | Scrolling | Off screen | On an element | Snapped | Whitespace |
|---|---|---|---|---|---|---|---|---|
| Free viewing | 6609 | 79% | 0% | 17% | 4% | 43% | 0% | 35% |
| Task | 3742 | 67% | 0% | 21% | 11% | 32% | 0% | 35% |

## Interface roles

| Phase | Role | Viewing time | 95% CI | Never looked | First look (s, median) | Visits | Attention per area |
|---|---|---|---|---|---|---|---|
| Free viewing | whitespace | 44.6% | 38.7% to 51.4% | 0% | 0.1 | 50.1 | – |
| Free viewing | image media | 15.7% | 11.4% to 19.6% | 0% | 5.0 | 15.2 | 1.34 |
| Free viewing | heading | 13.1% | 9.2% to 17.6% | 0% | 0.5 | 21.5 | 0.69 |
| Free viewing | spec data | 11.9% | 8.3% to 15.6% | 0% | 19.2 | 11.0 | 0.40 |
| Free viewing | rating review | 3.1% | 1.4% to 5.0% | 9% | 10.6 | 6.9 | 0.28 |
| Free viewing | button cta | 2.4% | 1.4% to 3.5% | 9% | 31.9 | 4.7 | 0.27 |
| Free viewing | price | 2.4% | 1.3% to 3.6% | 9% | 17.5 | 5.6 | 0.43 |
| Free viewing | navigation | 1.9% | 1.1% to 3.0% | 9% | 1.3 | 5.0 | 0.60 |
| Free viewing | ad promo | 1.9% | 1.0% to 2.8% | 0% | 2.1 | 4.0 | 0.38 |
| Free viewing | body text | 1.7% | 0.7% to 2.8% | 9% | 0.8 | 4.4 | 0.39 |
| Free viewing | fine print | 1.3% | 0.6% to 2.1% | 18% | 29.6 | 3.5 | 0.31 |
| Free viewing | form input | 0.2% | 0.1% to 0.4% | 45% | 17.8 | 0.8 | 0.08 |
| Task | whitespace | 48.7% | 40.2% to 58.0% | 0% | 0.2 | 21.0 | – |
| Task | spec data | 17.1% | 8.5% to 26.5% | 9% | 8.2 | 5.6 | 0.25 |
| Task | image media | 11.4% | 6.2% to 18.8% | 9% | 2.3 | 4.5 | 1.12 |
| Task | heading | 10.0% | 6.6% to 13.4% | 0% | 0.3 | 7.8 | 0.60 |
| Task | rating review | 3.2% | 1.2% to 6.3% | 9% | 10.2 | 3.4 | 0.28 |
| Task | body text | 1.9% | 0.3% to 4.7% | 36% | 0.3 | 1.8 | 0.19 |
| Task | ad promo | 1.8% | 0.7% to 3.3% | 27% | 0.9 | 1.5 | 0.12 |
| Task | price | 1.5% | 0.7% to 2.5% | 9% | 13.0 | 1.3 | 0.35 |
| Task | button cta | 1.4% | 0.3% to 2.7% | 55% | 22.1 | 1.5 | 0.00 |
| Task | navigation | 1.3% | 0.5% to 2.2% | 36% | 1.9 | 1.6 | 0.49 |
| Task | form input | 1.0% | 0.1% to 2.5% | 64% | 18.2 | 1.5 | 0.00 |
| Task | fine print | 0.8% | 0.3% to 1.6% | 36% | 13.2 | 1.6 | 0.29 |

*Attention per area*: share of viewing time divided by the share of the visible screen area the role occupied; above 1 = looked at more than its size predicts.

![roles](fig_roles.png)

![attention per area](fig_attention_index.png)

## Free viewing vs task (which roles gain attention when people have a goal)

| Role | Free | Task | Difference | n | p (Holm) |
|---|---|---|---|---|---|
| spec data | 11.9% | 17.1% | +5.2% | 11 | 1 |
| whitespace | 44.6% | 48.7% | +4.1% | 11 | 1 |
| form input | 0.2% | 1.0% | +0.8% | 11 | 1 |
| body text | 1.7% | 1.9% | +0.2% | 11 | 1 |
| rating review | 3.1% | 3.2% | +0.1% | 11 | 1 |
| ad promo | 1.9% | 1.8% | -0.1% | 11 | 1 |
| fine print | 1.3% | 0.8% | -0.4% | 11 | 1 |
| navigation | 1.9% | 1.3% | -0.7% | 11 | 1 |
| price | 2.4% | 1.5% | -0.9% | 11 | 1 |
| button cta | 2.4% | 1.4% | -1.0% | 11 | 1 |
| heading | 13.1% | 10.0% | -3.1% | 11 | 1 |
| image media | 15.7% | 11.4% | -4.3% | 11 | 1 |

*Wilcoxon signed-rank test per role across participants (needs 5 or more), Holm-adjusted.*

## Below the fold

| Phase | Viewing time on content below the first screen | 95% CI |
|---|---|---|
| Free viewing | 18.2% | 11.1% to 26.9% |
| Task | 24.0% | 13.4% to 34.7% |

## Options and the choice

| Participant | Chosen | Most viewed | Viewing time per option |
|---|---|---|---|
| p01 | corvo-pro-15 | aster-14 | aster-14 8%, corvo-pro-15 1%, lumen-air-13 5%, tessera-16 7% |
| p02 | tessera-16 | corvo-pro-15 | aster-14 0%, corvo-pro-15 15%, lumen-air-13 0%, tessera-16 3% |
| p03 | corvo-pro-15 | tessera-16 | aster-14 0%, corvo-pro-15 1%, lumen-air-13 0%, tessera-16 7% |
| p04 | lumen-air-13 | lumen-air-13 | aster-14 1%, corvo-pro-15 2%, lumen-air-13 16%, tessera-16 3% |
| p05 | lumen-air-13 | lumen-air-13 | aster-14 2%, corvo-pro-15 8%, lumen-air-13 22%, tessera-16 0% |
| p06 | lumen-air-13 | lumen-air-13 | aster-14 1%, corvo-pro-15 4%, lumen-air-13 22%, tessera-16 1% |
| p07 | lumen-air-13 | lumen-air-13 | aster-14 0%, corvo-pro-15 0%, lumen-air-13 12%, tessera-16 0% |
| p08 | corvo-pro-15 | corvo-pro-15 | aster-14 2%, corvo-pro-15 15%, lumen-air-13 10%, tessera-16 4% |
| p09 | corvo-pro-15 | corvo-pro-15 | aster-14 0%, corvo-pro-15 18%, lumen-air-13 10%, tessera-16 4% |
| p10 | lumen-air-13 | tessera-16 | aster-14 0%, corvo-pro-15 14%, lumen-air-13 17%, tessera-16 24% |
| p11 | aster-14 | aster-14 | aster-14 6%, corvo-pro-15 6%, lumen-air-13 4%, tessera-16 4% |

The most viewed option was the chosen one for **7 of 11** participants (chance 25%; one-sided binomial p = 0.00756).

## What people said mattered vs where they looked (task)

Spearman correlation per participant between the questionnaire rating of each attribute and the viewing time on elements about it: median **rho = 0.17** (n = 11; one-sided Wilcoxon rho > 0: p = 0.0244).

## Does the result depend on the gaze model?

| Phase | Model | Spearman rho of role ranking vs main model |
|---|---|---|
| Free viewing | EyeTrax | 0.90 |
| Task | EyeTrax | 0.78 |

## LLM labels vs human labels

| Pair | Elements | Agreement | Cohen's kappa |
|---|---|---|---|
| LLM vs human1 | 144 | 78% | 0.73 |
| LLM vs human2 | 144 | 71% | 0.64 |
| human1 vs human2 | 144 | 89% | 0.86 |

## Where people looked on the page

![free](fig_page_free.png) ![task](fig_page_goal.png)
