# Aggregation study, steps S2 to S5 (frozen BEFORE any S2-S5 number is computed)

Written: 2026-12-29, after S0 / S1 (PROTOCOL_V20.md). The owner asked to run all remaining steps tonight, so this is the
REDUCED version of the plan (Codex's "reduced" option): only data already on disk, no new map download, no 250 m grid. What
is cut and why is stated in "Cuts". Every rule below is fixed before the first S2-S5 number exists.

Status of the evidence: Chicago, NYC, SF, DC, SF ZIP, DC clusters and Austin (native 0.01-degree cells) have all been scored
before, so they are DEVELOPMENT targets. The only held-out data are NEW zonings of Austin (merged cells, never scored).

## Facts that motivate the steps (from S1, PROTOCOL_V20)
- Learned allocators win at Chicago / NYC (and narrowly Austin), but a fixed additive rule wins at all four SF / DC targets.
- The learned allocator's TV relative to the best fixed rule grows when the same trips are put in coarser zones
  (SF 1.03 -> 1.61, DC 1.10 -> 1.36).
- Additive rules (counts or covariates of a zone) are aggregation-consistent: the share of a union of zones is the sum of
  the shares. The learned allocators are not: they score a zone from its averaged features (log densities, mix entropy,
  relative log area, contrast), so the share of a union is not the sum of the parts' shares.

## Common definitions
Allocation metric: demand-weighted TV of per-slot shares (DC scored hourly), exactly `evaluate` of s1_audit.py. S1 showed
that the ranking by TV equals the ranking by fully strict MAE at every target, so TV is the decision metric; fully strict
MAE / RMSE (same slot totals for every allocator, as in S1) are reported for the official targets.
Uncertainty: paired moving-block bootstrap over days (7-day blocks, 1000 draws, seed 0) for every key difference in TV.
Helpers (unchanged rule of the paper): SF <- Chicago, NYC; DC <- Chicago, NYC, SF; Chicago <- NYC, SF; NYC <- Chicago, SF;
Austin <- Chicago, NYC, SF. Helpers are always at NATIVE zones for the new allocators below (no scale matching), except where
saved scale-matched predictions of the old method are reported as a reference.

## S2: data (script `s2_build.py`, output `data/s2/`, log `../results/s2_build.txt`)
1. Nested development zonings from the same trips: for SF (243 tracts) and DC (206 tracts), area-weighted KMeans of tract
   centroids (the paper's own block method) with K = round(R/2), round(R/4), round(R/8), round(R/16), random_state 0..4
   (5 families per level; 20 zonings per city). Empty clusters are dropped. Trips, POI counts, jobs, residents, rail,
   enplanements of a zone are exact sums over its tracts; zone features are `feats` of aggregate.py on Mm @ frac (as for
   the archived coarse targets). The two official coarse zonings (SF ZIP, DC clusters) are kept as they are.
2. Held-out zonings: Austin 0.01-degree cells merged into aligned squares of 2 x 2, 3 x 3 and 4 x 4 cells (cell row / column
   from cell_lat / cell_lon; merged square = floor(index / k)). Same exact sums. Austin frac from data/s0_grid_austin.npz.
   These zonings have never been scored; their trips are read only inside S5 after the S4 choice is written down.
3. Checks: trips of every zoning sum exactly to the city's trips; features of an identity zoning reproduce the archived
   features (max abs difference reported).

## S3: is there an aggregation effect? (script `s3_test.py`, output `../results/s3_test.txt`)
Learned allocator used for the controlled test: the paper's XGBoost allocator (xgb_save.py settings: 18 features, robust
scaling on pooled helpers, 9 calendar features, Tweedie, 400 trees, depth 6), trained on NATIVE helpers, 5 runs (seeds 0-4,
800 sampled slots per helper per run), ensemble mean of shares. It is trained once per target city and then applied to any
zoning of that city, in two ways:
- DIRECT: applied to the zone features of the zoning;
- FINE-THEN-SUM (FTS): applied to the tracts, tract shares summed into the zones.
Also reported (saved predictions, no training): the neural final method (eh/eo 10-run ensembles) FTS from its saved tract
predictions, and DIRECT at the two official coarse targets.
Effect per zoning: Delta = (TV_direct - TV_FTS) / TV_direct. Reading, fixed now: "aggregation effect present" if the mean
Delta over the 5 families is >= 5% at BOTH of the two coarsest levels (R/8, R/16) in BOTH cities. Also reported: TV of
food-count and jobs + residents at every zoning, and the ratio TV_allocator / TV_best-fixed-rule by level.
If the effect is absent, S4 still runs (the plan's fallback paper: when is additive allocation enough).

## S4: aggregation-consistent allocators (script `s4_dev.py`, output `../results/s4_dev.txt`)
Candidate A, mixture of additive rules (MAR): p_r(t) = sum_k pi_k(t) s_rk, where s_rk is zone r's share of the city total of
component k. Components (13): the 8 POI-count layers (food, retail, office, transit, education, health, leisure, civic;
counts = expm1(X[:, :8]) x area), LODES jobs, residents, rail stations, area, airport enplanements. A component whose city
total is 0 is dropped in that city and pi renormalised over the rest. pi(t) is one vector per slot type (48 half-hours x
{working day, weekend or holiday} = 96 types), fitted on the helpers only by EM of the multinomial mixture likelihood of the
helpers' trips (each helper city weighted equally, i.e. its trips rescaled to the same total), 200 EM iterations from the
uniform vector, plus a Dirichlet prior of 1 pseudo-trip per component and type. No target data. Aggregation-consistent by
construction.
Candidate B, hybrid (HYB): 0.5 x MAR + 0.5 x neural final method. The neural part is aggregation-consistent by being used
FINE-THEN-SUM wherever a finer official unit exists (SF ZIP and DC clusters <- tracts; nested zonings <- tracts; Austin
merged squares <- cells); at native targets it is the saved prediction itself. Weight 0.5 fixed now, never tuned.
Development targets: chicago, nyc, sf, dc, sf_zcta, dc_cluster (6 official) + the 40 nested zonings (reported separately).
Choice rule (fixed now): the candidate (A or B) with the lower mean over the 6 official targets of TV / TV_best-fixed-rule.
Framing rule: "method" framing only if the chosen candidate has lower TV than BOTH the neural final method (the best saved
learned version at that target: final M where it exists, else final N) AND the Chi et al. allocation at >= 5 of the 6
official targets and its mean TV is >= 5% lower than the neural final method's; otherwise "diagnostic" framing (the paper
reports the aggregation analysis and the candidates honestly, without a better-method claim).

## S5: held-out test on Austin merged zonings (script `s5_heldout.py`, output `../results/s5_heldout.txt`)
Run once, after the S4 choice is written into this file. Allocators: chosen candidate, the other candidate, food-count,
jobs + residents, Chi-equivalent (food-count, per S1 A3), neural final N and M (FTS from saved Austin cell predictions),
XGBoost-N (DIRECT and FTS, as in S3). Metric: TV, plus fully strict MAE / RMSE with Austin's archived slot totals
(austin_eval.py). Success, fixed now: the chosen candidate has lower TV than the neural final method (M) AND than the best
fixed rule at >= 2 of the 3 merged zonings. Reported whatever the outcome. Austin is ride-hailing 2016-17 and sparse.

## Cuts (reduced plan) and what they mean for claims
- No 250 m grid, no OSM re-download, no NYC point data, no Porto: the fine unit is the finest official unit on disk (tracts,
  Austin cells), so FTS is "fine-official-unit-then-sum", not a density surface. No claim about continuous densities.
- Held-out evidence is one city (Austin) at new zonings; the paper must say so.
- The neural model is not retrained; its FTS uses saved tract / cell predictions.

## Amendment 1 (written after Codex's review of this protocol, BEFORE any S3-S5 number; S2 had only built zonings)
1. Nesting. The S2 zonings are rebuilt as true hierarchies: for family f, level 1 = area-weighted KMeans(R/2, random_state f)
   of tract centroids; level l+1 = area-weighted KMeans(K_{l+1}, random_state f) of the level-l zone centroids, so every zone
   is a union of zones of the level below. They are "nested repeated partitions": boundary and scale vary together
   within a family; the 5 families give boundary sensitivity, not independent replications.
2. Official coarse targets. Before FTS is used at SF ZIP / DC clusters, s3 checks zone by zone and slot by slot that the
   tract trips summed by the membership equal the official coarse trip file (max abs difference reported; if not 0, those
   two targets are dropped from the controlled comparison).
3. MAR estimation. One common component set per target: components with a positive city total in the target AND in every
   helper (so the likelihood is the same mixture for all cities; ordinary EM is valid). Each helper's trips of a slot type
   are rescaled so that every helper's total equals the smallest helper total of that slot type; prior 1 pseudo-trip per
   component and slot type.
4. DC hourly scoring: predicted half-hour counts (share x the archived strict slot total, no target data) are summed into
   hours, as in s1_audit.py; TV is computed on those hourly sums.
5. Added comparator for MAR (matched-component intensity transfer, MCI): the published model class with the same
   components: p_rt proportional to sum_c n_rc a_ct with one non-negative intensity a_ct per component and slot type shared
   by all helpers (fitted by maximising the helpers' multinomial likelihood, L-BFGS on log a, same rescaling and the same
   prior expressed as 1 pseudo-trip), then applied to the target's counts. MAR transfers component demand FRACTIONS;
   MCI transfers per-unit INTENSITIES.
6. Added metric: inconsistency TV(p_DIRECT, p_FTS) per zoning, and absolute TV differences beside the relative ones.
7. Choice and framing use cities equally: average the official targets within a city first (SF = sf, sf_zcta; DC = dc,
   dc_cluster), then over the 4 cities. Method framing additionally requires the chosen candidate to beat the neural final
   method used FTS (where FTS exists) and MCI; uncertainty intervals are reported for every framing comparison.
8. Austin is described as a held-out PARTITION test of an already examined city, not as independent external validation.

## Result of S4 (recorded before S5 was run; `../results/s4_dev.txt`)
City-equal mean of TV / best fixed rule: HYB 0.908, MCI 0.974, MAR 0.977, neural final 1.023, Chi 1.060.
CHOICE: HYB (0.5 MAR + 0.5 neural final, fine-then-sum where a finer official unit exists).
HYB beats the neural final method at 4 of 6 official targets (loses at Chicago, TV -8.5%, and NYC, -1.7%: the two development
cities of the neural method), Chi at 6 of 6, MCI at 4 of 6 (loses at DC tracts and DC clusters), neural FTS at both coarse
targets; city-equal mean TV 7.6% lower than the neural final method. FRAMING: DIAGNOSTIC (the method rule needed >= 5 of 6
wins against the neural final method and against MCI). Side results: neural FTS vs neural DIRECT at the official coarse targets:
SF ZIP TV 0.343 vs 0.476, DC clusters 0.392 vs 0.437. MAR's weights concentrate on food and jobs (all other components ~0).
S5 is run with PICK = HYB.

## Result of S3 (recorded 2026-12-29; `../results/s3_test.txt`)
Official coarse targets are exact unions of tracts (zone-by-zone, slot-by-slot difference 0), so they stay in the comparison.
S3 statistic (mean Delta = (TV_DIRECT - TV_FTS) / TV_DIRECT of the XGBoost allocator over 5 nested families):
SF R/8 10.1% [9.7, 10.5], SF R/16 26.4% [25.9, 26.9], DC R/8 3.7% [2.2, 4.9], DC R/16 13.2% [8.9, 16.9].
READING: NOT PRESENT by the fixed rule (DC R/8 is below 5%). Descriptive: Delta is about 0 at the mild levels in SF (R/2 -0.4%,
R/4 -2.2%) and 4.0% / 8.7% in DC; at the official coarse targets Delta is 19.2% (SF ZIP) and 11.2% (DC clusters) for XGBoost
and 27.9% / 10.2% for the neural final method (FTS vs DIRECT M). The inconsistency TV(p_DIRECT, p_FTS) is 0.18-0.29 at every
level, also where Delta is about 0, so inconsistency is not error (as stated in Proposition 2). Even FTS predictions lose ground
to the best fixed rule as zones get coarser (neural FTS ratio SF 1.03 -> 1.20, DC 1.10 -> 1.21), so a second part of the growing
gap is not aggregation inconsistency.

## Result of S5 (recorded 2026-12-29; `../results/s5_heldout.txt`, run once with PICK = HYB)
HYB vs neural final M (FTS): -2.8% (2x2), -3.0% (3x3), -4.9% (4x4) lower TV, i.e. HYB is WORSE at all three; vs best fixed rule
(food): +4.7%, +5.5%, +6.3% better. Success 0/3 -> FAIL. Descriptive (listed allocators, no rule): XGBoost-N FTS is the most
accurate allocator at all three merged zonings (TV 0.436 / 0.369 / 0.307) and beats XGBoost-N DIRECT by 12.5% / 25.8% / 29.4%.
Overall framing for the paper: DIAGNOSTIC (S4 rule), no better-method claim; HYB and FTS are reported with their wins and losses.

## Checks after the review of the write-up (descriptive; no rule and no S3-S5 number changed)
1. `s3_bound.py` -> `../results/s3_bound.txt`: the inconsistency of S3 was weighted by predicted slot totals at half-hour slots,
   while the share error uses observed slot totals (DC hourly). Recomputed with matched weights: TV values reproduce
   s3_test.txt to 5e-5; matched and predicted-weight inconsistency differ by at most 0.0067; the bound of Proposition 2
   holds at all 42 merged zonings (|change| / bound: mean 0.17, max 0.68).
2. `s3_xgbn.py` -> `../results/s3_xgbn.txt`: native-helper XGBoost, 10 runs, at every official target. Reproduces the paper's
   native values exactly (Chicago 2.779 / 7.517, NYC 7.988 / 18.233).
3. `s3_xgbn_boot.py` -> `../results/s3_xgbn_boot.txt`: scale-matched minus native XGBoost MAE, paired 7-day block bootstrap,
   2000 draws: DC tracts +2.0% [+1.0, +3.0], SF ZIP -4.4% [-4.6, -4.1], DC clusters +38.6% [+36.4, +41.1],
   Austin +1.7% [+1.6, +1.8] (SF identical by construction). Scale matching helps XGBoost only in Chicago, NYC and SF ZIP;
   the paper's claim that it helps "a neural and a gradient-boosting allocator" was corrected.
