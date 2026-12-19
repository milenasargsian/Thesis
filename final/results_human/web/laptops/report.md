# Attention on the web page: laptops

Model: **UniGaze (b16_joint)**, calibrated per person on calib + val dots. 11 participant(s). Hits: inside an element, or within 1.5 cm of one. Samples while the page was scrolling are left out. Means over participants with 95% bootstrap CI.

## Data quality

| Phase | Samples | Usable | No gaze | Scrolling | Off screen | On an element | Snapped | Whitespace |
|---|---|---|---|---|---|---|---|---|
| Free viewing | 6609 | 79% | 0% | 17% | 4% | 43% | 30% | 6% |
| Task | 3742 | 67% | 0% | 21% | 11% | 32% | 30% | 5% |

## Interface roles

| Phase | Role | Viewing time | 95% CI | Never looked | First look (s, median) | Visits | Attention per area |
|---|---|---|---|---|---|---|---|
| Free viewing | image media | 21.4% | 15.8% to 26.6% | 0% | 3.9 | 14.8 | 1.67 |
| Free viewing | spec data | 18.4% | 12.6% to 25.1% | 0% | 19.1 | 12.1 | 0.49 |
| Free viewing | heading | 15.5% | 12.8% to 18.1% | 0% | 0.5 | 23.5 | 1.08 |
| Free viewing | ad promo | 8.8% | 6.6% to 11.3% | 0% | 0.5 | 11.1 | 2.25 |
| Free viewing | navigation | 7.8% | 4.4% to 12.0% | 0% | 0.2 | 6.9 | 1.23 |
| Free viewing | whitespace | 6.5% | 1.9% to 11.8% | 0% | 2.3 | 8.9 | – |
| Free viewing | fine print | 4.9% | 3.0% to 7.1% | 0% | 24.5 | 7.9 | 0.97 |
| Free viewing | rating review | 4.8% | 2.3% to 7.5% | 0% | 12.4 | 7.7 | 0.74 |
| Free viewing | button cta | 4.7% | 2.5% to 7.1% | 9% | 10.9 | 8.2 | 0.78 |
| Free viewing | body text | 3.7% | 2.2% to 5.3% | 0% | 0.5 | 6.7 | 0.83 |
| Free viewing | price | 3.4% | 1.9% to 5.0% | 9% | 19.5 | 4.7 | 0.60 |
| Free viewing | form input | 0.1% | 0.0% to 0.3% | 82% | 12.6 | 0.2 | 0.00 |
| Task | spec data | 25.8% | 14.5% to 37.8% | 9% | 7.0 | 7.3 | 0.49 |
| Task | image media | 17.5% | 10.3% to 27.5% | 0% | 0.5 | 5.7 | 1.96 |
| Task | heading | 13.5% | 9.4% to 17.9% | 0% | 0.3 | 8.7 | 1.02 |
| Task | ad promo | 10.1% | 3.5% to 18.5% | 9% | 0.4 | 5.1 | 1.60 |
| Task | fine print | 7.5% | 2.6% to 13.2% | 36% | 9.9 | 4.8 | 1.95 |
| Task | navigation | 7.0% | 3.7% to 10.8% | 9% | 1.0 | 5.6 | 1.32 |
| Task | whitespace | 5.5% | 1.7% to 9.9% | 9% | 4.7 | 4.8 | – |
| Task | rating review | 4.4% | 1.0% to 10.2% | 18% | 14.4 | 2.6 | 0.22 |
| Task | button cta | 3.5% | 0.9% to 6.8% | 36% | 9.0 | 3.1 | 0.26 |
| Task | body text | 2.9% | 1.5% to 4.3% | 9% | 0.4 | 2.7 | 0.63 |
| Task | price | 2.2% | 0.9% to 3.8% | 36% | 21.2 | 1.5 | 0.49 |
| Task | form input | 0.0% | 0.0% to 0.0% | 100% | – | 0.0 | 0.00 |

*Attention per area*: share of viewing time divided by the share of the visible screen area the role occupied; above 1 = looked at more than its size predicts.

![roles](fig_roles.png)

![attention per area](fig_attention_index.png)

## Free viewing vs task (which roles gain attention when people have a goal)

| Role | Free | Task | Difference | n | p (Holm) |
|---|---|---|---|---|---|
| spec data | 18.4% | 25.8% | +7.5% | 11 | 1 |
| fine print | 4.9% | 7.5% | +2.6% | 11 | 1 |
| ad promo | 8.8% | 10.1% | +1.3% | 11 | 1 |
| form input | 0.1% | 0.0% | -0.1% | 11 | 1 |
| rating review | 4.8% | 4.4% | -0.3% | 11 | 1 |
| navigation | 7.8% | 7.0% | -0.8% | 11 | 1 |
| body text | 3.7% | 2.9% | -0.8% | 11 | 1 |
| whitespace | 6.5% | 5.5% | -1.0% | 11 | 1 |
| price | 3.4% | 2.2% | -1.1% | 11 | 1 |
| button cta | 4.7% | 3.5% | -1.2% | 11 | 1 |
| heading | 15.5% | 13.5% | -2.1% | 11 | 1 |
| image media | 21.4% | 17.5% | -3.9% | 11 | 1 |

*Wilcoxon signed-rank test per role across participants (needs 5 or more), Holm-adjusted.*

## Below the fold

| Phase | Viewing time on content below the first screen | 95% CI |
|---|---|---|
| Free viewing | 25.4% | 16.9% to 35.2% |
| Task | 34.2% | 20.7% to 47.9% |

## Options and the choice

| Participant | Chosen | Most viewed | Viewing time per option |
|---|---|---|---|
| p01 | corvo-pro-15 | tessera-16 | aster-14 11%, corvo-pro-15 12%, lumen-air-13 19%, tessera-16 20% |
| p02 | tessera-16 | corvo-pro-15 | aster-14 0%, corvo-pro-15 30%, lumen-air-13 0%, tessera-16 25% |
| p03 | corvo-pro-15 | tessera-16 | aster-14 0%, corvo-pro-15 4%, lumen-air-13 8%, tessera-16 18% |
| p04 | lumen-air-13 | lumen-air-13 | aster-14 4%, corvo-pro-15 3%, lumen-air-13 21%, tessera-16 4% |
| p05 | lumen-air-13 | lumen-air-13 | aster-14 16%, corvo-pro-15 12%, lumen-air-13 39%, tessera-16 0% |
| p06 | lumen-air-13 | lumen-air-13 | aster-14 5%, corvo-pro-15 11%, lumen-air-13 34%, tessera-16 1% |
| p07 | lumen-air-13 | lumen-air-13 | aster-14 0%, corvo-pro-15 0%, lumen-air-13 16%, tessera-16 0% |
| p08 | corvo-pro-15 | corvo-pro-15 | aster-14 2%, corvo-pro-15 27%, lumen-air-13 15%, tessera-16 7% |
| p09 | corvo-pro-15 | corvo-pro-15 | aster-14 1%, corvo-pro-15 26%, lumen-air-13 13%, tessera-16 4% |
| p10 | lumen-air-13 | lumen-air-13 | aster-14 2%, corvo-pro-15 22%, lumen-air-13 29%, tessera-16 29% |
| p11 | aster-14 | aster-14 | aster-14 18%, corvo-pro-15 6%, lumen-air-13 11%, tessera-16 4% |

The most viewed option was the chosen one for **8 of 11** participants (chance 25%; one-sided binomial p = 0.00119).

## What people said mattered vs where they looked (task)

Spearman correlation per participant between the questionnaire rating of each attribute and the viewing time on elements about it: median **rho = 0.10** (n = 11; one-sided Wilcoxon rho > 0: p = 0.125).

## Does the result depend on the gaze model?

| Phase | Model | Spearman rho of role ranking vs main model |
|---|---|---|
| Free viewing | EyeTrax | 0.84 |
| Task | EyeTrax | 0.94 |

## LLM labels vs human labels

| Pair | Elements | Agreement | Cohen's kappa |
|---|---|---|---|
| LLM vs human1 | 144 | 78% | 0.73 |
| LLM vs human2 | 144 | 71% | 0.64 |
| human1 vs human2 | 144 | 89% | 0.86 |

## Where people looked on the page

![free](fig_page_free.png) ![task](fig_page_goal.png)
