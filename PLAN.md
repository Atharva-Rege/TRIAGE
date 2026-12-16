# Analysis plan: lock-verified sections

This file holds the two sections of the project's analysis plan whose SHA-256 is recorded in every TRIAGE lock file
(`triage.lock.plan_gates_sha` hashes section 7, `triage.test2.plan_7b_sha` hashes section 7b). The lock and test runners
refuse to run if either section changes, so both are kept byte-identical to the plan used for the paper. Other sections of
the plan (development notes) are not part of the code release.

## 7. Gates

Run in order; stop and report on any failure. All gates use val only. The area under the gap curve is $A=\int_0^1\max\big(0,\ \bar D_H-\bar D(f)\big)\,df$ over the window fraction $f=K/N(0.5)$, computed by the simulator.

| gate | when | data | pass condition | if it fails |
|---|---|---|---|---|
| G0 headroom | Mon 5 Oct | val, CPU simulator, nnU-Net | the oracle field reaches $\bar D_H-0.002$ with ≤ 50 % of $N(0.5)$ windows on both datasets (change 2; the plan's 30 % BraTS value is reported alongside) | window skipping cannot pay: fall back to B1 (mirror allocation only) or rethink before writing GPU code |
| G1 signal | Tue 6 Oct | val, CPU simulator | change 3: judged on AMOS, where the risk signal reaches $\bar D_H-0.003$ with ≤ 1.6× the oracle's windows and its $A$ is at least 25 % smaller than entropy-mass routing; on BraTS (one window covers the tumour) only "not worse than entropy" is required | train S1 once; if $g$ is still no better than entropy, the metric-aware claim is gone and the paper becomes a plain plug-and-play cascade (consider MIDL instead) |
| G2 fidelity | Thu 8 to Fri 9 Oct | val, real sparse inference | real $\bar D$ at $\lambda^{\star}$ within 0.003 of the simulator; val $\Delta\bar D\ge-0.001$ vs heavy default with the lower 95 % bootstrap bound ≥ -0.005 | larger τ, lower λ for large structures, refit β |
| G3 speed | Sat 10 Oct | val, timing harness | heavy passes reduced ≥ 4× at $\lambda^{\star}$ on both datasets (change 2); inference-stage latency below the heavy default | report the honest curve and claim only what holds |
| G4 lock | Sat 10 Oct | | configs hashed, pre-registration committed, test touched once per (dataset, heavy, λ grid) | |

Pre-registration (frozen before the first test run by `python -m triage.cli lock`, which writes `results/triage/lock.json` with the SHA-256 of this section, `configs/triage.yaml`, every `fit.json` and the `triage/` code, plus the locked (τ, κ, β, λ⋆) and λ grid per dataset and heavy; the repository keeps no markdown beyond PLAN, CURRENT and TABLES, so there is no separate `PREREG_TRIAGE.md`; `triage.cli test` refuses to run if the config, a fit or this section changed since the lock):
- **H1 (primary)**: TRIAGE at $\lambda^{\star}$ is non-inferior to the heavy default on test, margin 0.005 mean Dice, judged by the lower bound of the paired bootstrap 95 % CI, for nnU-Net and U-Mamba on both datasets. Operationally: per-case mean Dice from the repository evaluator (`scout evaluate`, the same code for every method), one-sided bootstrap p = P(mean Δ ≤ −0.005), Holm-adjusted across the two heavies within a dataset, pass if the adjusted p < 0.025 (with one heavy this is exactly the 95 % CI bound). The heavy default is the comparator used on val: mirroring on, step 0.5 (for U-Mamba this is not its README's `--disable_tta` setting, which is reported as an extra row).
- **H2 (primary)**: heavy passes per volume reduced ≥ 4× at $\lambda^{\star}$ on both datasets (change 2).
- **H3**: at matched heavy passes, gain routing beats entropy routing and ROI cropping (paired bootstrap on test Dice).
- **H4 (secondary)**: at $\lambda^{\star}$, TRIAGE uses no more heavy passes than the heavy without mirroring while matching the heavy with mirroring.
- Fixed in advance: the $\lambda^{\star}$ rule (5.7), metrics, bootstrap with 5000 resamples, Holm correction across heavies, the post-processing protocol.

## 7b. Gates and pre-registration for v2

Section 7 above is hashed by the v1 lock and must stay byte-identical. v2 has its own lock (`python -m triage.cli lock --version v2` writes `results/triage/lock_v2.json`: SHA-256 of this section 7b, `configs/triage_v2.yaml`, every v2 `fit.json`, the miss tables and the `triage/` code, plus the locked (τ, κ, β, λ⋆) per dataset and heavy). `triage.cli test --version v2` refuses to run if any of them changed. All v2 gates use val or the scout's out-of-fold train outputs; the test set is not read for any v2 decision before the v2 lock, including descriptive statistics not already in the 8 Oct audit.

| gate | when | data | pass condition | if it fails |
|---|---|---|---|---|
| G5 miss signal | Wed 14 to Thu 15 Oct | AMOS out-of-fold train (180, M1 cross-fitted over 5 folds) and val; BraTS the same where available | at v1's λ⋆ pass count per case (matched passes), round 0 with $\tilde r$ lowers the mean uncovered scout error $B_U$ (5.15) by ≥ 20 % on AMOS against $r$; and on val, simulator Dice at matched windows is never more than 0.0005 below $r$ on any pair | keep only the presence term in M1 and drop the table; idea #12 (error head) only if time remains |
| G6 follow signal | Wed 14 Oct | val, CPU simulator at v1's λ⋆ windows | on AMOS, ≥ 30 % of the outside-window heavy-recoverable gain (heavy right, TRIAGE wrong, $T=0$) lies in components 26-connected to an in-window heavy-scout disagreement of the same class pair; and simulated follow-ups (script 81) recover ≥ 30 % of that gain with ≤ 1.25× v1's windows | drop the continuation term (follow); keep recentre; try M2-geo only if the near-but-not-touching share is ≥ 30 % |
| G7 v2 fit | Fri 16 to Sat 17 Oct | val, real runs, rule 5.7 | per pair: val Δ vs heavy default ≥ v1's val Δ − 0.0005; mean passes ≤ 1.25× v1's; AMOS val scans more than 1 point below the heavy ≤ v1's count; outside-window term of the audit decomposition (E1) no larger than v1's; stress test E5 on val (below) passes | ship whichever subset of M1, M2, M3 passes on its own (ablation fits); if none, v2 is not run on test and the paper reports v1 with the audit |
| G8 lock v2 | Sat 17 to Sun 18 Oct | | `lock_v2.json` written, v1 `lock.json` still verifies, v2 test touched once per (dataset, heavy) | |

Stress test E5 (val in G7, test in H8): with a fixed seed chosen before the run, for each scan pick foreground classes and set the scout posterior of class $c$ to confident background ($p_c\to10^{-4}$, renormalised) inside an axis-aligned block covering part of that organ, then rerun selection and fusion. Two strata: **adjacent** (the true organ also crosses the face of a round-0 window) and **far** (it does not). Pass on val: in the adjacent stratum, v2 recovers at least half of the heavy default's Dice on the injected class relative to the scout-only value; in the far stratum, v2's loss on that class is no larger than the scout's own (sanity).

Pre-registration v2:
- **H5 (primary for v2)**: TRIAGE v2 at its $\lambda^{\star}$ is non-inferior to the heavy default on test, same operational rule as H1 (margin 0.005, one-sided paired bootstrap, Holm across the two heavies, adjusted p < 0.025), all four pairs.
- **H6 (primary for v2)**: heavy passes per volume reduced ≥ 4× against the heavy default on both datasets.
- **H7 (robustness, AMOS)**: tail loss $\mathcal T=\frac1N\sum_{\text{scans}}\max\big(0,\ \bar D_H-\bar D-0.01\big)$ is lower for v2 than for v1 (one-sided paired bootstrap, Holm across heavies, adjusted p < 0.025). Reported alongside: the number of scans more than 1 point below the heavy, and the audit's outside / rim / core decomposition for v2.
- **H8 (stress, test images, synthetic misses)**: protocol E5 on all test scans with the pre-chosen seed; in the adjacent stratum, v2's loss relative to the heavy default on the injected class is lower than v1's (one-sided paired bootstrap, p < 0.025, per dataset and heavy, Holm across heavies); far stratum reported.
- **C (reported, not tested)**: the miss certificate $\hat\alpha$ (5.15) per dataset.
- Fixed in advance: comparator (heavy with mirroring, step 0.5), evaluator, bootstrap with 5000 resamples, Holm, post-processing protocol, λ⋆ rule (5.7), $R=3$, $K_{\max}=48$, snap 8, $a=100$, the miss-table bins.
- Disclosure, verbatim in the paper: "TRIAGE v2 was designed after an audit of v1's locked test outputs that identified failure modes (no v2 quantity was fitted or selected on test). v2 was fitted on validation data and on the light model's out-of-fold training outputs, locked, and run once on test. v1 is the pre-registered first result; both are reported."

## 8. Experiments (not part of the code release)
