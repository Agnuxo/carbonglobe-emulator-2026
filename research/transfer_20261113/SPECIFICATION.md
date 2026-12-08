# Frozen transfer experiment and operating protocol

Version: 2. Decision time: 2026-11-13, before any new-study training or official evaluation.
Implementation: src/transfer_experiment_20261113.py.
Frozen SHA256: 230680807f1ec9a3ccd89c8739ac149284cb5c1b5eaa5b11707fcbd213fa2905.

## Research question

Does excluding the uncertain five auxiliary initial-state channels and future forcing improve transfer to the SSP test domain, after separately testing the published height/AGB encoding hypothesis? A lower source-domain MSE is not evidence that hidden SSP performance improves.

## Data and target gate

Year 40, December index 11, target channels 0 and 1. The complete raw-file comparison covers all 54,152 training sites and all 15 ages. Maximum differences for initial and terminal cached height/AGB are zero. Target month receipt: target_month_audit.json; derived machine gate: target_gate.json. The original and clone train_ydec SHA256 is f66fb9b6c11dc086753aa0c34f5d5d103b09808004fc7511b8e9e240386f8a5a. Preparation must refuse a missing, failing or mismatched receipt.

Target normalization is height/10.90645 and AGB/3.39567. Export exactly 185,130 unique rows and columns id,height,agb in sample_submission.csv order. Every output must be finite and nonnegative.

## Frozen model comparison

Two arms: curve2 (36 features), full (1,209 features). Both use the complete initial age curve, the state at the query age, a log-age interpolated age+40 anchor capped at age 500, and log(age),log(age+40). curve2 retains only height/AGB; full uses all seven state channels and the historical eight climate summaries. The canonical feature order, cleaning and inference logic are fixed by the code hash.

Two seeds per arm: 20261113 and 20261114. Width 512, depth 3, GELU, LayerNorm, dropout 0.20. AdamW learning rate 0.0003, weight decay 0.04, cosine schedule, batch size 2,048, maximum 30 epochs, patience 5, gradient clipping 1.0. Mixed precision trains the network. Normalized residuals are added to the anchor; inference and evaluation clamp nonnegative. The training objective is the unconstrained residual MSE. Preprocessing fits a fixed sample of 120,000 training rows only, with standard deviation floor 1e-4 and clipping to [-8,8].

Geographic blocks use (mask_row//20)*100+mask_column//20. A seeded shuffle followed by greedy size balancing creates five folds. Split seed: 20261112. Folds 2–4 train; fold 0 selects the epoch; fold 1 is opened only after the four fits. Fold 1 is reserved for this experiment but was not untouched throughout the project's history. Preparation hashes the complete partition and verifies disjoint blocks.

The single audit reports both target errors, all ages, training-defined climate-distance tertiles and a 2,000-replicate geographic block bootstrap (seed 20261113). Audit results are descriptive and cannot choose an arm, decoder or blend weights. Equal two-seed ensembles are fixed in advance.

Both raw and community_affine inference are exported. The frozen empirical community decoder is height=(stored+0.900947)/0.876341 and AGB=(stored+0.401412)/0.876. The remaining five channels are unchanged. The observed zero offsets are checked; the slopes are not certified by organizers. Known-label affine round trips validate implementation consistency, not this empirical hypothesis.

## Reproducibility gates

Save weights, complete feature scaler, configuration, seed, code/data/partition fingerprints, environment and train/tune history. Reload weights and verify a held-out inference probe with atol=rtol=1e-6. Resume only completed fits whose fingerprints match; incomplete fits restart from their fixed seed. Final inference never trains or fits weights.

Historical CUP0000/CUP0222 inference is a separate diagnostic using existing checkpoints. CPU replay differed by 0.0007332856 at worst and failed its declared tolerance; it is not certified. GPU replay restores historical TF32 and 256-site chunks, and must pass atol=rtol=1e-6 against an existing original CSV before its paired decoder candidate is eligible.

## Official evaluation policy

Preserve selected S1109.csv, submission 58145080, public MSE 0.060, until an eligible reproducible candidate has a strictly better official score. Rounded ties preserve the incumbent.

Query the authenticated submission allowance immediately before each upload; never assume quota from elapsed hours. First evaluate the fixed CUP0000 community decoder if its raw replay passes. Then evaluate the two predeclared two-seed arm ensembles, with frozen community decoder, subject to their gates and the real remaining quota. Do not tune decoder constants or recover hidden labels through leaderboard probes. No new-study blend weights may be fitted to the public score.

The local training runner cannot upload to Kaggle or alter final selection. Log every submitted CSV SHA256, configuration, submission ID, status, score and decision. Reject duplicate hashes. The leaderboard score and the geographic audit are different measurements.

## GPU handover

Reserved device: GPU-d60d12af-82b8-9913-7a5e-1177e774dafa (physical GPU 1). Keep other GPU workloads untouched. Both old and new programs use /srv/ai-data-250-a/ieee-carbon/gpu1_ieee.lock.

1. Complete CPU smoke checks, raw-source target gate, preparation manifest and systemd unit validation before signaling the old job.
2. Save the existing unit and state. Send only SIGTERM to the main process of ieee-carbon-gpu1.service with systemctl kill --signal=SIGTERM --kill-whom=main. Its handler finishes the current trial. Do not use systemctl stop during a trial.
3. Wait in nonblocking observations for natural inactive state and ExecMainStatus=0, for at most 12 minutes. If it does not drain, do not force termination or launch competing GPU work; inspect the current trial and coordinate.
4. Disable automatic startup of the drained old unit without stopping or deleting it. Install and start ieee-carbon-transfer-20261113.service. Its wrapper rechecks the old unit is inactive and the experiment code hash is unchanged; each GPU child must acquire the same exclusive lock.
5. The wrapper runs historical inference (600-second bound), then the four-fit study (7,200-second internal bound, 7,290-second outer bound). A diagnostic failure is recorded and blocks that candidate, but does not cancel the independent study.
6. The new unit uses four CPU threads, a 12 GiB memory limit, no automatic restart, a 8,100-second total runtime bound and a 90-second graceful stop allowance. It preserves completed weights. It never schedules itself repeatedly.
7. Verify a real training epoch and the physical GPU process after launch. On failure, preserve logs and checkpoints, investigate the concrete fault, and restart only the affected compatible stage. Rollback to the original service requires the new unit inactive and the common lock released; do not run both.
8. Once the study releases the GPU, run the separately reviewed historical champion recovery on the same UUID and lock. Recovered weights that differ from historical predictions are a new candidate, not proof that S1109 has been reproduced.

## Deadlines and continuity

Kaggle closes 2026-11-16 05:00 UTC (06:00 Europe/Madrid). Experimental training stops before 04:35 UTC. Supplementary materials close at the end of 2026-11-15 AoE: 2026-11-16 11:59:59 UTC. Deliver before the Kaggle deadline where feasible.

A complete final package must include the selected submission ID, one-page report (maximum two), code, dependencies, hardware/data layout and every required trained weight plus preprocessing state. Files must reproduce the selected CSV without retraining. A byte-exact recomposition from saved prediction arrays alone does not satisfy this model-reproducibility requirement.

The hourly continuation task reads ACTIVE_SESSION.json and the canonical continuity note to avoid competing changes. Preserve champion selection, other competitions and existing evidence. No messages to other people are sent.
