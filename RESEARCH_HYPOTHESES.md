# Research hypotheses and falsification register

Retrospective synthesis of historical protocols plus explicitly labeled proposed follow-ups. These summaries are not a claim of original preregistration. See [version log](logs/README.md) for source provenance and detailed formulas.

| ID | Hypothesis | Falsification or limitation | Current status |
|---|---|---|---|
| H1 | Source fidelity and necessary-condition audits prevent invalid optimization | Raw/canonical mismatch or invalid bounds; passing is not sufficient | Gates and schema documented |
| H2 | Coverage-first construction plus lexicographic search protects service priority | Independently verified lower coverage or worse vector under paired budgets | Historical regression motivated v0.6.1; no general optimality |
| H3 | Learned candidate ranking improves same-budget construction | No improvement versus unrestricted and heuristic Top-K; runtime overhead | Exploratory; teacher bias and architecture confounds |
| H4 | Dynamic graph context captures relevant route state | Matched ablation fails; numerical parity fails | Architecture and labels jointly changed; pure ablation pending |
| H5 | Finite-horizon counterfactual preference improves over one-step imitation | Verified paired comparisons tie/regress | Mixed v0.7.2: 4 wins, 7 losses vs imitation |
| H6 | Complementary solver arms improve equal-total-budget search | Shared portfolio fails to beat standalone | 11/11 wins vs unrestricted in reused NA validation; not blind |
| H7 | Instance-conditioned Bayesian allocation improves on uniform before search | Equal-cap seven-policy validation ties/regresses; undercoverage | Training complete; 46 grouped ties, 74.33% nominal-90 coverage; full validation 11 ties; unserved coverage 64.55%; [v0.7.5 diagnostics implemented](logs/v0.7.5.md) |
| H8 (proposed) | Cross-fitted models and calibrated correlated predictions improve allocation reliability | No gain on independent cases or poor calibration | Partial evidence: v0.7.6 coverage improved at width cost; v0.7.7 joint scores improved in the full CLI, but all selections still tied uniform; no allocation gain |
| H9 (proposed) | Strong baselines and multi-seed external evaluation establish transfer | Effects disappear under fixed fair budgets, seed variation or independent geography | Not tested; exposed EU is exploratory |

## v0.7.5 decision diagnostics

The fixed seven-policy evaluation is unchanged. Report per-case lexicographic regret against the best observed policy, observed marginal predictive coverage by metric, utilization, fallback reasons and per-arm time-to-target. Six synthetic tests passed; full validation 11/11 verified, adaptive tied uniform, observed regret in four cases. These diagnostics are descriptive; no threshold/model updates using this validation. [Protocol](docs/selector_v075.md).

## v0.7.6 calibration hypothesis

Test whether case-block split conformal expansion on NA Train improves held-out unserved-count coverage at usable interval width. Compare raw and calibrated intervals on identical outer-fold predictions. Report simultaneous coverage, marginal coverage, width and tail misses. Do not tune using reused validation. This is selector-only cross-fitting, not neural cross-fitting or a new allocation policy. [Protocol](docs/selector_v076.md). Real calibration completed: 70.65% to 97.69% marginal coverage, 56.52% to 95.65% simultaneous coverage, normalized width 19.67% to 33.75%. Coverage improvement demonstrated internally; usable sharpness and decision utility unresolved. [Evidence](logs/v0.7.6.md).

## v0.7.7 dependence hypothesis

Case-out-of-fit unserved-count residual correlations of 0.927–0.996 across matched case-budget blocks motivate a regularized low-rank shared-factor predictive model. Test against independent joint draws on identical held-out case splits; estimate dependence from fit-side residuals only. Compare energy/variogram scores and marginal metrics before decision testing. Pooled residual dependence does not establish conditional covariance or causality for uniform allocation. The implemented matched-marginal plug-in factor reduced offline energy and cross-arm variogram scores while all 46 selected allocations remained uniform. No decision improvement demonstrated; full archive CLI completed and reproduced. [Protocol](docs/selector_v077.md) · [Evidence](logs/v0.7.7.md).

## v0.7.8 sequential-allocation hypothesis

Intermediate arm outcomes and exhaustion states may reduce allocation uncertainty under a hard total cap. Retrospective v0.7.7 sweep analysis found 18 observed oracle gaps, 417 additional served visits across five and 332,447 seconds of travel-only improvement across 13. The fixed NN-only split is a strong same-cap comparator (15 wins, 30 ties, one loss). Two-arm initial probes and constrained-oracle bounds are exploratory on exposed data. Test a fixed policy using only revealed observations; account for continuation/restart costs before online claims. Falsifier: no paired objective improvement over fixed NN-only or unfair total work. [Evidence](logs/v0.7.7.md).

Reproduced v0.7.8 results: no sequential variant beats fixed NN-only in the charged-restart experiment. Ideal continuation is unverified, and conditioned variants have weight degeneracy. Primary hypothesis not supported on the exposed cohort; no runtime change. [Protocol](docs/selector_v078.md) · [Evidence](logs/v0.7.8.md).

## v0.7.9 dataset expansion hypothesis

Increasing distinct and structurally diverse problem cases may improve the basis for predictive modeling. First audit all 264 original cases without changing the frozen 84-case benchmark or using solver outcomes to select additional cases. Report shortages, static adapter compatibility, duplicate flags and feature coverage. Audit completed: 38 static region-only candidates, no new strict NA/EU candidates; four similarity groups require review, including two NA pairs spanning old outer folds. Actual routing eligibility and modeling gains remain untested. A separately versioned cohort and independent verifier are required before training. [Protocol](docs/dataset_expansion_v079.md).

## v0.7.9.1 expanded benchmark

Group-aware split plans and independent route verification precede any new learning. Test whether all 38 candidates pass the fixed compatibility gate; any failure blocks freeze. Group links are conservative and do not establish independence. [Protocol](docs/expanded_benchmark_v0791.md). All 38 candidates passed, v2 frozen with 74 training cases in 71 groups. All four flagged pairs share identical compared non-matrix fields; retain grouped travel-matrix variants for future sensitivity tests. No development cases with fleet-minimization flag. Model-level group CV and expanded-cohort training remain pending.

## v0.8.0 graph feature hypothesis

On frozen v2 group folds, graph descriptors reduce group-balanced normalized mean absolute error of posterior median unserved predictions relative to scalar features, with identical fit cases and model assumptions. Also test decision utility against fixed NN-only; negative results retained. A/B/C descriptive only. [Protocol](docs/graph_features_v080.md). Completed: C/D group MAE 11.64812% / 12.27302%; primary directional hypothesis not supported. All allocations uniform. 36/71 groups improve, 29 worsen, six tie. [Evidence](logs/v0.8.0.md).

Follow-up hypothesis: heterogeneous problem regimes, only 42–43 fit groups per fold and limited shared-regression capacity may restrict adaptation despite feature standardization. Larger independent cohorts and more expressive conditional models may alleviate this, but causality and scaling behavior remain untested. Preserve all cases and the negative result; no post-hoc tuning on exposed folds. Test compact fold-local learned graph representations and subsequent operators against fixed NN-only and scalar baselines.

## Shared comparison contract

Compare verified lexicographic Objective B vectors per paired case/seed. Record wins/ties/losses, first differing component, actual route replays, elapsed wall time, training cost and uncertainty. Do not collapse the priority vector to an arbitrary weighted score. A gate pass establishes validity under supported source semantics, not optimality or superiority. External generalization requires separately acquired independent cases, not a relabeled development holdout.

Primary sources: [validity](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/problem_validity.md), [objective](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/objective_b.md), [ranking](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/neural_search.md), [rollout](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/rollout_v072.md), [portfolio](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/portfolio_v073.md), [selector](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/selector_v074.md), [validation](https://github.com/schunsukesuzuki/global_vrp_sample_1/blob/61612e7e645e59f086ae2020c7963ac42948e7e6/docs/validation.md).

## v0.8.1 learned representation hypothesis

A compact fit-only learned graph embedding improves group-balanced normalized MAE over scalar features (primary) and random encoder (control), without changing the Bayesian decision head. Fixed schedule and folds; no outcome-driven tuning. [Protocol](docs/graph_representation_v081.md). Completed: F worsens primary MAE, E improves; effective dimensional collapse in F. See [results](logs/v0.8.1.md).

## v0.8.2 scaling hypothesis

More optimizer updates and wider latent representations may improve adaptation, but do not add independent samples. Compare fixed 200/2000 updates, 12/6 vs 32/16 widths and matched diversity penalty. Preserve all cases and negative results; primary I-C, diagnostics G-F, H-G, I-H and wide random controls. [Protocol](docs/graph_scaling_v082.md). Aggregate results: G/F and H/G worsen group MAE; I/H improves modestly but I/C remains worse. More steps and width alone do not improve this fixed experiment. Independent data diversity and effective supervisory signal remain open hypotheses, not proven causes. H/I show one improvement and zero regressions against uniform, but fixed NN-only remains stronger. Archive audit confirms near-one effective dimension in G/H/I, persistent fit/test error gaps and target PR 1.105 after standardization; causality unresolved. [Results](logs/v0.8.2.md).

## v0.8.3 query-conditioned operator hypothesis

A learned budget-dependent graph kernel reduces group-balanced normalized MAE relative to a matched scalar linear control. Random scalar and graph kernels distinguish field representation from supervised training. Test 75% held-budget interpolation on held groups; no claim of continuous-budget generalization beyond measured queries. Keep dataset frozen; expand and retrain only after v083. [Protocol](docs/neural_operator_v083.md). Completed: N-K primary hypothesis not supported; L/M outperform K in MAE, L wins aggregate unserved vs NN-only but advantage depends on pb-0079. L best held-budget MAE. [Audit](logs/v0.8.3.md). Next: v084 independent data expansion and matched training-size comparisons; no guaranteed scaling benefit.

## v0.8.4 dataset scaling hypothesis

Additional independent and structurally diverse fit groups may improve held-group learned-operator MAE and decision utility relative to fixed random controls. Preserve v2 folds, preassign nested fit sizes and separate new-cohort evaluation before outcome access. Size and regime diversity are confounded; report both. Measure target spectra, retain failures, no assumed scaling benefit. [Protocol](docs/dataset_v3_v084.md). Stage A/B completed. Unserved target PR rises 1.1053 to 1.2607; four-target PR 3.9158 to 3.9795. Size and regime diversity remain confounded. Fixed NN-only leaves 8,273 unserved vs hindsight Oracle35 5,965 on combined Train. No learned-operator performance claim yet. Stage C fixed-protocol retraining is the next falsification step; new evaluation already exposed through summaries. [Audit](logs/v0.8.4.md).

Stage C implementation fixes the v083 architecture and optimization, records fit-only target and per-query latent spectra, and compares matched K/L/M/N across nested sizes. New evaluation metrics are averaged across five fits without inflating the unique sample size. Execution pending.

### v0.8.4 completed falsification results

25 tests passed; 30 fits, 120 heads. New evaluation improves all K/L/M/N at 151 vs 42 mean groups in both modes and all folds; old OOF worsens at full expansion. N remains worse than M on aggregate MAE; old held full latent PR 1.31689 to 1.02155 despite rising target PR. Scaling alone does not resolve collapse under this design. L aggregate gain depends on two cases, learned N no robust allocation gain. Size and regime composition confounded. Next prospective hypotheses: shared versus regime-conditioned residual response, fit-only residual spectra, uncertainty propagation and reserved-group calibration; lock matched comparisons before running. [Final audit](logs/v0.8.4.md).

## v0.8.5 preregistered point-fit hypothesis

Regime conditioning and graph residual learning improve held-group unserved MAE. Primary S-R, separate old and new cohorts; fit improvement alone insufficient. Q-P, R-Q, S-Q diagnostic. Fixed all-new fits, full/held-75%, single seed. [Protocol](docs/regime_residual_v085.md). No results yet.

Stage A complete: S-R fit improves, held unserved MAE worsens in both cohorts/modes; new four-target MSE improves; Q-P old improves. Preserve negative primary result. Next hypothesis: more independent measured cases at fixed P/Q/R/S may narrow the generalization gap. No loss tuning or evaluation reassignment during scaling comparison. [Audit](logs/v0.8.5.md).

### v0.8.5 A.1 preregistration

Before external expansion, test objective alignment (T-S, U-T) and FiLM (V-S, W-U) under fixed400; evaluate checkpoint selection separately using only fit-internal groups. Fixed weights 4:1:1:1, Huber delta 1, identity-initialized FiLM. No external evaluation tuning. [Protocol](docs/loss_film_v085.md).

### v0.8.5 A.1 results

Fixed400 objective/FiLM contrasts are mixed. Fit-internal selected U improves aggregate old and new held unserved MAE versus original R under full and held-75%; new four-target MSE worsens in full. 39/50 selected durations below 400. This supports the candidate complete estimator, not an isolated learned-kernel effect (R uses unweighted ridge). Prospective matched random-Huber and graph-free Huber controls, larger independent real-derived cohorts, locked evaluation and multiple seeds. [Audit](logs/v0.8.5.md).

### v0.8.5 A.2 — external expansion

External measured cases may improve held-group fit of U; separate loss/readout benefits from learned graph features with matched random and graph-free weighted-Huber controls before external outcome access. Source and size confounded, preserve old roles and reserve new evaluation. [Protocol](docs/external_dataset_v085.md). A.2a inventory completed: 250 parsed, 249 review candidates, 243 provisional screened groups. No measured solver or prediction outcomes yet; all prospective hypotheses remain open. Cross-source grouping and source semantics must be resolved before freeze.

A.2b protocol locked before outcome access: header-fleet partial-coverage derived task, conservative matrix dependence screen, group-level external holdout and nested v3/half/all fits. Local review pending; no hypothesis outcome yet. [Protocol](docs/dataset_v4_v085.md).

A.2b completed with frozen group assignments and verified OR compatibility. All 248 selected cases qualified; no new response measurements or model-level hypothesis outcome. Evaluation qualification summaries exposed. Keep fixed splits, matched controls and source/size confounding explicit in A.2c/d.
