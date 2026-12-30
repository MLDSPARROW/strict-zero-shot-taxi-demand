# Aggregation study, steps S0 and S1 (frozen BEFORE any S0 or S1 number is computed)

Written: 2026-12-29, after the Transportmetrica A desk rejection and the redesign plan (aggregation study; plan and Codex
answers in Desktop\taxi_novelty_kb). The owner approved S0 and S1 on 2026-12-29. No new data, no new training. Only saved
predictions and archived inputs are used. SF and DC are development data from now on (they were held out for the old method).

Facts known before writing (from reading code, not from new numbers):
- Region features: POI layers are log1p of the AREA-WEIGHTED MEAN density (aggregate.py `feats`), so density x area is an exact
  count and adds up over merged regions. The Chi et al. baseline uses these counts (chi_baseline.py `counts`), with
  h = sum_c n_{r,c} a_{c,t}, so it is additive. Its protocol already records that it collapses to "share proportional to food
  POIs" (food = column 0; order food, retail, office, transit, education, health, leisure, civic).
- A fine-grid intensity model was screened once on 2026-10-01 (one seed, about 1 km cells, deep net): Chicago 2.44 / 9.25,
  NYC 8.49 / 20.59, worse than the region heads; stopped as incomplete. Recorded here as prior evidence for S4.

## S1: baseline audit (`s1_audit.py`, output `../results/s1_audit.txt`)

Targets: chicago, nyc, sf, dc, sf_zcta, dc_cluster, austin. City totals per slot exactly as the archived scorers
(paper_numbers.py for chicago/nyc, coarse_eval.py `totals` for sf/dc/sf_zcta/dc_cluster, austin_eval.py for austin).

Allocators (saved predictions only):
- Uniform; Jobs-proportional; Jobs + residents.
- Chi et al. allocation, 10-run ensemble (out_cal/chi_<tag>_seed0-9).
- Final method with native helpers (N) and scale-matched (M): equal average of the eh and eo 10-run ensembles
  (chicago/nyc: out/ files as paper_numbers.py; others: out_cal/ files as coarse_eval.py / austin_eval.py).
- XGBoost allocator with scale-matched helpers (out_xgb/xgb_sm_<tag>.npy), if its shape matches the target's slots.
- Two fixed diagnostic rows, decided now: Food-count proportional, All-POI-count proportional (counts = expm1(X[:, :8]) x area
  of the target's region features). No fitting.

Metrics per target and allocator:
1. Fully strict MAE / RMSE (archived definition, DC scored hourly).
2. Allocation only: MAE / RMSE with the TRUE total of every slot (diagnostic).
3. Share metrics on slots with a positive true total, weighted by the true slot total: total variation
   TV = 0.5 sum_r |q - p|, and KL(q || p) with p floored at 1e-6 and renormalised. DC: on hourly sums.
4. Static TV: TV between the year-total true share vector and the demand-weighted mean predicted share vector.

Audit checks:
- A1 reproduction: recomputed strict MAE / RMSE equal the archived values (results/paper_numbers.txt, coarse_eval.txt,
  chi_eval.txt, austin_eval.txt, eval_sf.txt, eval_dc.txt) within 0.01. Any mismatch is reported and explained before S2.
- A2 same totals: one total vector per target, used for every allocator (structural assert).
- A3 Chi additivity: confirmed by code (above). Numeric: Spearman correlation of the Chi ensemble's mean share with the
  food-count share, per target, and the mean over regions of the coefficient of variation of Chi shares across slots.

Reading (descriptive, no new claim): does the ranking at each target change between strict MAE, allocation-only MAE and TV?
Is the Chi result reproduced by the food-count row? Stop rule from the plan: if A1 or A2 fails, fix that before any S2 work.

## S0: heterogeneity statistic on the six old cases (`s0_hetero.py`, output `../results/s0_hetero.txt`)

Cases and observed gains (N minus M, relative MAE) are fixed from results/scale_gain.txt: Chicago 11.32, DC clusters 4.32,
NYC 1.96, Austin 0.57, SF ZIP 4.06, DC tracts 1.47. Reference statistic: finest-helper area ratio (Spearman rho +0.71).

Zonings and cells: grid_<city>.npz (40 x 50 cells, 16 features, frac, cell_km2). Coarse targets: tract-to-unit assignment
recomputed with the build_coarse_targets.py code. Matched helper blocks: KMeans partitions p1..p10 recomputed with the same
code (aggregate.py search, random_state r); accepted only if the sorted block areas equal the saved data/agg/*_static.npz
areas (max difference < 1e-6 km2), otherwise flagged. Austin: frac built from austin_fine_static.npz and
austin_regions.geojson with the grid_prep.py method.

Cell features: the 16 grid features, standardised by the pooled mean and SD of covered cells of the case's cities.
Zone weights w_rc = frac x cell_km2, normalised per zone.

Primary statistic (model-based, zero-shot for the target):
1. Reference log density g0(x) = beta'x, fitted on the case's helpers at NATIVE zones only: maximise the multinomial
   likelihood of each helper's year-total region shares under shares proportional to sum_c frac x km2 x exp(beta'x_c),
   helpers weighted equally, ridge 0.01 on beta, L-BFGS.
2. Jensen gap of every zone: J_r = log sum_c w_rc exp(g0_c) - sum_c w_rc g0_c.
3. What a model trained on helper zones absorbs: ridge regression (alpha 1) of J on [zone mean of the standardised cell
   features, log area] over all helper zones of the condition (N: native; M: native coarser helpers + the 10 partitions of
   the finer ones pooled); predict J_hat for the target zones.
4. b_r = J_hat_r - J_r; p_r = g0 share of target zone r (no target trips); S = log sum_r p_r exp(b_r) - sum_r p_r b_r.
5. Case statistic dS = S_N - S_M (positive = matching should reduce the aggregation error).
Secondary (model-free): D_r = sum over features of the within-zone weighted variance; same steps 3-5 with D in place of J
and S_D = 0.5 Var_p(D - D_hat).

Reading (descriptive only; six cases cannot decide anything): "supportive" if dS > 0 in at least 5 of 6 cases AND the
Spearman rho of dS with the gain is at least +0.71. Not supportive: the theory still goes to S3 (the real test), but S3 will
test model-free dispersion, model-based gap and area side by side. Known limits, stated now: the 40 x 50 grid has 1 to 21
cells per zone and different cell sizes per city, so J and D are underestimated for small zones (SF, DC tracts, Austin).

## Result of S1 (recorded 2026-12-29; `../results/s1_audit.txt`)
A1 PASS: every archived strict (and archived allocation-only) MAE / RMSE reproduced within 0.01. A2 PASS: one total vector per
target. A3: Chi shares equal food-count shares (Spearman +1.000 at six targets, +0.972 NYC; almost constant over the day), and
the food-count row reproduces the Chi numbers to three decimals at SF, DC, SF ZIP, DC clusters and Austin.
Rankings are the same by strict MAE, allocation-only MAE and TV at every target, so no gap is explained by totals or metric.
Learned allocators are best only at Chicago (final M) and NYC / Austin (XGBoost M). At all four SF / DC targets a fixed
additive rule is best (food count at SF tracts and SF ZIP, jobs + residents at DC tracts and DC clusters); final M ranks 5th to
8th of 9. Ratio of final TV to the best fixed rule's TV, same trips: SF 1.03 (tracts) -> 1.61 (ZIP), DC 1.10 (tracts) -> 1.36
(clusters). Stop rule not triggered.

## Result of S0 (recorded 2026-12-29; `../results/s0_hetero.txt`)
All partitions and coarse memberships rebuilt exactly (10 of 10 block-area matches everywhere, coarse areas difference 0).
dS > 0 in 1 of 6 cases; Spearman rho with the gain: dS +0.09, dS_D +0.03, area ratio +0.71. Reading: NOT SUPPORTIVE.
Matched helper blocks have a LARGER Jensen gap than the targets in most cases, so on this grid matching does not move the
helpers' mixing toward the target's. The 40 x 50 grid confound (cell size 0.21 to 0.93 km2 by city; Austin cells larger than
its zones) was stated before the run and remains. Consequence for the plan: the claim "a mixing statistic says when to match"
is not supported by the old cases; S3 tests it again only on a common metric grid, as a secondary question.
