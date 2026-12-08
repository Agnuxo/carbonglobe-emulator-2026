# Independent composition audit: S1109

Date: 2026-11-13. Scope: read-only inspection of the historical source and deterministic arithmetic checks. No retraining, leaderboard query, upload, or modification of historical components was performed by this audit.

## Acceptance contract

A full reproducer must load official input arrays, frozen transforms, trained weights/readouts and frozen mixture coefficients. It must generate the final CSV without reading historical prediction CSV/NPY files. Existing component CSVs may be used only in a separate verification command. The already recovered byte-identical composition is valuable evidence, but does not by itself meet that inference contract.

Use scenario order `ssp126, ssp585`, site order `0..6170`, and ages `[1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]`. Preserve the official template order by explicit ID matching. There must be 185130 unique IDs and columns `id,height,agb`.

The final targets are already normalized by `S=[10.90645,3.39567]`. Avoid a second division. Source code selects December (month11), year40. Root separately verified the complete cached targets against raw source values.

## Notation

- `positive(x)=maximum(x,0)`.
- `cap(x)` clips normalized height to `[0,35/10.90645]` and normalized AGB to `[0,+infinity)`.
- `A`: unclipped, normalized raw-test age-shift anchor, calculated in float64.
- `P2=positive(A)`.
- `N1`: unclipped normalized SSP rollout from the seed1 S06 neural weights.
- `Q1`: unclipped normalized stationary-forcing rollout from those same weights.
- `N2,N3,N4`: unclipped normalized SSP rollouts from the other three frozen neural seeds.
- `H`: nonnegative normalized HRC rollout equivalent to the historical S03 CSV.
- `C[a,k]=(slope,intercept)`: the 60 frozen, training-fitted anchor affine parameters.
- `Lmap`: H2 quantile-mapped-input LightGBM prediction, normalized.
- `Lback`: H2 age-interpolated forward-map of physical Lmap, then normalized; retain negatives.
- `Emap`: normalized S06 rollout after the H2 quantile mapping of all seven initial-state variables.
- `L2`: H3 normalized float32 LightGBM prediction.
- `L3aff,L3nc`: H4 normalized float32 delta-model predictions, with and without climate.
- `Eaff`: normalized S06 rollout using H4 affine-decoded, physically bounded initial state.

The source raw anchor uses linear interpolation in log age at age+40. Search indices are clipped to1..14 and interpolation weight to0..1, so age540 is capped at the supplied age500 state. Do not substitute PCHIP or a linear-age interpolator.

## Component formulas

| Component | Exact construction before CSV serialization |
|---|---|
| P2_anchor_raw | positive(A) |
| S06_nn_clamp | positive(N1) |
| C01_anchor_affine | positive(A * C[...,slope] + C[...,intercept]) |
| C02_delta_v2 | positive(A + N1 - Q1) |
| C_blend_v2_w0.3 | positive(0.7*A + 0.3*N1) |
| C03_blend_twoemu_w0.3 | positive(0.7*A + 0.15*N1 + 0.15*H) |
| C04_pervar_h0.3_a0.45 | positive((1-w)*A + w*N1), w=[0.3,0.45] |
| C04_pervar_h0.45_a0.3 | positive((1-w)*A + w*N1), w=[0.45,0.3] |
| C05_perage_0.2to0.4 | positive((1-w_age)*A + w_age*N1), w_age=0.2+0.2*log(age)/log(500) |
| C06_selfcal_w0.309_s1 | positive((1-w)*A + w*N1), with the self-calibration formula below |
| C07_ens4_w0.309 | positive(0.691*A + 0.309*mean(N1,N2,N3,N4)) |
| C10_Lmap | positive(Lmap) |
| C11_Lmap_back | Lback, explicitly NO clipping |
| C13_Emap_raw | positive(Emap) |
| C15_stack3 | 0.5142735622832454*P2 + 0.2667419698371031*C13 + 0.21898446787965148*C10 |
| C16_L2map | positive(L2); L2 is already normalized |
| C17_L3aff | positive(L3aff); the generator already applied the height cap |
| C18_L3nc | positive(L3nc); the generator already applied the height cap |
| C19_Eaff | positive(Eaff); already normalized, no extra height cap in its writer |
| C20_stack | cap(the frozen weighted combination below) |
| D01_crece_joven | cap(B + e1*d1), defined below |
| D02_crece_viejo | cap(B + e2*d2), defined below |
| D03_crece_medio | cap(B + e3*d3), defined below |
| D04_crece_x_calentamiento | cap(B + e4*d4), defined below |

Self-calibration: `r=abs(Q1-A)`; `tau=median(r)` over every scenario/site/age/target entry; `w_raw=1/(1+(r/max(tau,1e-12))**2)`; `w=clip(w_raw*(0.309/mean(w_raw)),0,1)`. The clip comes AFTER rescaling. Do not recompute the scale after clipping.

## C20 frozen coefficients and negligible residues

The six substantive coefficients, without renormalization, are:

| Component | Weight |
|---|---:|
| C18_L3nc | 0.059123986927643736 |
| C17_L3aff | 0.025405027620882415 |
| C16_L2map | 0.05211903554981096 |
| C15_stack3 | 0.8110523041209537 |
| C13_Emap_raw | 0.002418905183271288 |
| C04_pervar_h0.3_a0.45 | 0.04988074059743794 |

Original full coefficients are in `D:/PROJECTS/.cognition/cartera-gpu-20261107/mezcla_lb.json`. An explicit threshold `abs(weight)<=1e-14` removes8 nonzero residual coefficients. Reading each affected historical CSV gave the conservative direct error bound `sum(abs(w_i)*max(abs(P_i)))=1.0370317180963492e-15`. Clipping is nonexpansive. This bound covers C20 itself; still compare downstream D components and final S1109. There is no need to instantiate S01_state_only solely for its4.276e-17 C20 weight. HRC remains necessary through the substantive C03 path.

## Direction components D01--D04

Set `B=C20`. Decode the two initial-state targets in float64 with offsets `[-0.900947,-0.401412]` and slopes `[0.876341,0.876]`. Clip decoded physical height to[0,35] and AGB to[0,+infinity), then divide by S to obtain `I`. Growth is `G=B-I`, not B-A.

- d1 = G * (age<=30); e1 = +sqrt(0.003/mean(d1**2)).
- d2 = G * (age>=100); e2 = -sqrt(0.003/mean(d2**2)).
- d3 = G * (50<=age<=70); e3 = +sqrt(0.003/mean(d3**2)).
- d4 = G * z(delta_temperature); e4 = +sqrt(0.003/mean(d4**2)).

Every direction's mean square includes all scenarios, sites,15 ages and2 targets, including masked zero entries. Temperature is annual forcing channel0. Its delta is the last10-year mean minus the first10-year mean. Standardize delta jointly across both scenarios and all6171 sites: `z=(delta-mean(delta))/(std(delta,ddof=0)+1e-12)`. Broadcast over age/target. Preserve each D component's clipping before the outer mixture.

## H2/H3/H4 transform and numeric details

H2/H3 quantile maps use2001 percentiles from0..100. Test quantiles pool both SSP scenarios, separately for each age and each of7variables. Make the test quantile axis monotone with `maximum.accumulate(percentile + arange(2001)*1e-9)`; target quantiles come from the training initial states. `np.interp` computes in double precision, but `inv` writes into `empty_like(y)`, which casts the mapped initial states back to float32. Preserve that cast.

H2 back-map uses the training quantiles with the same monotonic jitter as the interpolation domain, test quantiles as values, and interpolates the two age curves bracketing age+40. It maps physical predictions; divide by S afterward. C11 intentionally retains its negative output.

H2 feature order: age, log(age), seven current states, seven anchor states, the105-value full curve. H3 appends mean and last-decade-minus-first-decade for non-bad forcing channels in their original ascending channel order.

H4 state decoding applies all7 frozen offsets/slopes. Channels0,1,2,3,6 are lower-clipped to0; height is upper-clipped to35; channels4/5 are not lower-clipped. H4 feature order: age, log(age), seven states, two anchor targets, thirty height/AGB curve entries, height-profile-maximum minus current height, optional retained-climate summaries. H4 boosters predict deltas relative to decoded current state divided by float32 S, NOT deltas relative to the age-shift anchor.

H2 saved L_map is physical float64 and its writer divides by float64 S. H3 L2_map is normalized float32 and its writer does not divide. H4 L3/E_aff arrays are already normalized with float32 S. Preserve these distinct dtype and scale transitions when checking1e-6 reproduction.

## Final outer composition and provenance

Use the24 frozen coefficients in `S1109_composition_manifest.json`, in its retained component order. The historical generator computes an affine combination around D01, then caps height to[0,35/S0] and AGB below at0, and joins to the official template. The recovered composition SHA is `58e4123e893837374f81c3a7b14e0bd85c9e18fbe294c9f491ea24ef7271f15a`.

The outer coefficient L1 norm is3.5384578574160677. Component errors can therefore be amplified; passing1e-6 on every component does not mathematically guarantee1e-6 on the final CSV. Require a separate final numerical comparison and report its maximum absolute/relative error.

S1109, C20 and C15 weights were historically fitted using public leaderboard scores. Keep their present coefficients frozen, document that provenance, and do not call historical optimization scripts or retrieve new leaderboard scores during inference. Their score-based predicted MSE is not an independent validation result.

## Source files inspected

- Original project src/: common.py, dataset.py, probes.py, anchor_variants.py, submit_nn.py, blend.py, blend_multi.py, blend_cond.py, blend_selfcal.py, blend_ensemble.py.
- cartera-gpu-20261107/: mezcla_afin.py, mezcla_lb.py/json, mezcla3.py, C15_stack3.json, direcciones.py, h2_resumen.py, escribir_l2.py, aiem_recoger_h4.py.
- cartera-gpu-20261107/aiem-eda/: h2_map.py, h3_clima.py, h4_afin.py.

This document certifies the inspected arithmetic contract only. It does not claim that missing neural weights, booster files or the HRC readout have been recovered, or that full weight-based inference has passed.
