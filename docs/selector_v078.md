# v0.7.8 — Sequential budget allocation (offline)

## Research contract

Can intermediate observations improve fixed-budget allocation beyond uniform and fixed NN-only? Reuse the v0.7.6 outer/inner case splits and v0.7.7 independent and correlated trajectory ensembles. This is an offline, selector-level experiment with frozen neural rankers and stored separate budget sweeps, not a resumable solver or an independent test. The imitation/rollout probe pair was selected using the exposed cohort in v0.7.7. All policies begin with one quarter of the nominal cap for each of these two arms. No future outcome is available to the decision function; the simulator reveals only a chosen arm and cap. Baselines and oracle are computed separately for evaluation only.

## State and conditioning

The state contains latest revealed objective vector, requested budget level and stop reason per observed arm, the best objective vector ever observed, and remaining nominal budget. Use the original 1,024 scenarios. If conditioning is enabled, for observed arm a at latest level u_a, compute the following kernel weight for scenario s (n is visits; h=0.05 fixed):

$$
w_s\propto \exp\left(-\frac{1}{2h^2}\sum_{a\in A_t}\left(\frac{Y^{(s)}_{a,u_a,1}-y_{a,u_a,1}}{n}\right)^2\right).
$$

Normalize weights with a log-sum stabilization. Use latest observation per arm rather than repeatedly counting earlier correlated outcomes. This is approximate kernel reweighting, not an exact posterior update of the Gaussian factor; no separately fitted observation likelihood, cross-objective likelihood or posterior calibration claim. Exhaustion masks that arm from subsequent actions but is not part of the likelihood. OOD is recorded, not used as a fallback for this offline comparison. Record effective sample size (ESS=1/sum_s w_s^2), including degeneracy.

## Action and cost

Each case has four nominal quarters (cap 1,000,000). The first two probes consume two quarters. Compare two deliberately separate cost models:

- **Restart (primary):** starting or rerunning an arm at level u costs u quarters, including work repeated from scratch. A previously observed arm must receive a strictly larger requested level. Use only actions affordable within the remaining cap; stop reasons of search_exhausted exclude further actions for that arm. Record sums of saved evaluations and algorithm times for every selected invocation, including probes. These are counterfactual stored-work sums, not measured new runs or wall time.
- **Ideal continuation (sensitivity only):** increase one arm's level by one for one quarter. This assumes that saved larger-cap results are obtainable by resuming earlier runs. Prefix equivalence, checkpoint/resume support and incremental cost have NOT been verified; do not claim actual replay counts or times under this assumption.

Let v be the incumbent Objective B vector and X_s the scenario objective of a candidate action with cost c. Rank by the following vector lexicographically:

$$
g_j=\frac{1}{c}\sum_s w_s (v_j-X_{sj})_+ \prod_{k<j}\mathbf{1}(X_{sk}=v_k).
$$

This prioritizes expected reduction in the first objective; subsequent components count improvements only when earlier components are tied. Tie-break by probability of strict lexicographic improvement, lower nominal cost, then fixed arm/level order. Stop if no positive expected gain or legal action; retain best observed vector. This greedy action heuristic is not a Bellman-optimal policy or an explicit value-of-information calculation.

## Comparisons and acceptance

Three sequential arms share the same probes, legal actions and decision score: independent-conditioned, correlated-unconditioned, correlated-conditioned. Compare with uniform (all four at 25%), fixed NN-only (imitation and rollout at 50%), and the hindsight Oracle35 from stored allocations. Oracle35 is not a global optimum or an achievable policy. Record paired lexicographic wins/ties/losses, total unserved, nominal budget, per-step ESS and candidate scores; compare actual stored-work sums only for restart mode. Primary hypothesis requires improvement against strong fixed NN-only under charged restart costs, not merely against uniform or under ideal continuation. If no improvement, retain the negative result. Do not tune using NA development validation or EU.

## Mac Studio

~~~bash
docker compose build api
docker compose run --rm api python -m pytest -q tests/test_selector_v076.py tests/test_selector_v077.py tests/test_selector_v078.py
docker compose run --rm api python -m app.selector_sequential \
  artifacts/neural_runs/ef48fb5a3f92 \
  --output artifacts/selector_sequential_v078/ef48fb5a3f92.json
~~~

CPU only; original training archive is required, output must be a new path outside it. No solver, worker, UI/API or original model changes. The CLI reuses the v0.7.6 archive gate. Local tests used the original frozen selector and portfolio with unrelated solver imports stubbed; 18 tests passed in 4.03 seconds. The offline preview used the supplied v0.7.7 analysis ZIP; the measurement hash matched its manifest. The supplied Mac Studio CLI report reproduced the stored-sweep results; its separate pytest stdout is not available. See [results](../logs/v0.7.8.md).

## Recorded audit

All 276 stored policy histories and 46 case-wise oracle sets were checked. Under restart costs no sequential policy beats fixed NN-only; ideal continuation is a sensitivity analysis only. See the [final version log](../logs/v0.7.8.md) for ESS distributions, ablations, cost accounting and case failures.
