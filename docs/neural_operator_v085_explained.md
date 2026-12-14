# Query-conditioned graph neural operator for logistics optimization — v0.8.5

Technical explanation of the implemented Stage A and Stage A.1 models, prepared before the external-data retraining gate of Stage A.2. This is a description of the existing research implementation, not a new algorithm release. Code and evidence reviewed at commit `afe93ad8701c7ea1372529075d808693f14317ba`; the Stage A.1 implementation was introduced at `6e7f57e03f3e8c1a0f8cd92c10d66fa7c321c98f`.

- [Stage A protocol](regime_residual_v085.md) · [Stage A.1 protocol](loss_film_v085.md) · [Versioned evidence](../logs/v0.8.5.md) · [Aggregate experiment manifest](../loss_film_manifest_v085.json)
- [Operator kernel](../app/graph_neural_operator_v083.py) · [Graph construction](../app/graph_encoder_v081.py) · [Residual model](../app/regime_residual_v085.py) · [Loss and FiLM experiment](../app/loss_film_v085.py)

Equations use single-line LaTeX in separate fenced `math` blocks (without dollar-sign delimiters or multi-line alignment environments). The literal implementation feature list remains a `text` block. In the formulas, ⊙ denotes elementwise multiplication, ⊘ denotes elementwise division, and elementwise powers are marked with ⊙ in the exponent.

## 1. Research problem: learning solver response, not solving a route

The existing OR/neural-ranking portfolio produces independently verified candidate routes. Its four arms are unrestricted constructive OR, heuristic Top-K, imitation Top-K, and neural Top-K. The operator learns how the measured behavior of each arm changes as a function of the routing problem and its allocated search budget.

Let G be a directed graph sampled from a routing instance, x its scalar problem descriptor, c its known problem regime, a the solver arm, and b the fraction of the maximum replay budget. The target is a vector-valued response function:

```math
\mathcal{F}:(G,x,c)\longmapsto[b\longmapsto Y(b)]
```

```math
b\in[0.25,1.0],\qquad Y(b)\in\mathbb{R}^{4\times4}
```

```math
Y_{a,b,1}=\frac{\text{unserved count}}{\text{number of visits}}
```

```math
Y_{a,b,2}=\frac{\text{used vehicle count}}{\text{number of vehicles}}
```

```math
Y_{a,b,3}=\log\left(1+\frac{\text{total travel seconds}}{\text{number of visits}}\right)
```

```math
Y_{a,b,4}=\log(1+\text{algorithm seconds})
```

The budget is a route-evaluation cap, not seconds or FLOPs. The measured training levels are 25%, 50%, 75%, and 100% of the cap (1,000,000 replay evaluations per case at full arm budget in the frozen sweep). Each measured case supplies 4 arms × 4 levels = 16 response vectors, or 64 scalar observations. These observations share the same instance; they are not 64 independent training samples.

This makes the model a response surrogate for a family of optimization problems. It does not predict the next vehicle or stop, construct a feasible route, replace the verifier, or establish that a chosen allocation minimizes the true logistics objective. It learns measured responses of the fixed solver/ranker configuration. A change to that configuration can change the target function.

### Why use an operator formulation?

A fixed graph embedding plus a linear budget feature can represent a limited family of response curves. A query-conditioned kernel instead permits the spatial/graph representation itself to change with b. The same parameters operate on sampled graphs of different sizes and can be evaluated at intermediate budget fractions.

The term *graph neural operator* is used here for a finite-sensor, query-conditioned map from a graph field to a response function. The implementation is a learned graph kernel with discrete mean quadrature. It contains graph-message-passing components and is related in spirit to operator learning (e.g. DeepONet's input-function/query decomposition), but is **not** an implementation of DeepONet, FNO, a PDE solver, or a proof of continuum/discretization convergence. It has no Fourier transform, no explicit physical PDE, no learned continuous spatial kernel, and no demonstrated extrapolation outside the budget interval. The graph is capped at 128 sampled nodes, so resolution independence is not established. Its distinction from a static graph embedding is query conditioning before nonlinear aggregation, not a claim that GNNs cannot learn operators.

## 2. Architecture and responsibility boundaries

```mermaid
flowchart TD
    A[Routing instance and directed travel matrix] --> B[Graph sampling and node features]
    A --> C[Scalar descriptors and known regime]
    D[Measured verified solver responses] --> E[Fit-only target normalization]
    C --> F[Regime-conditioned ridge baseline Q]
    E --> F
    F --> G[Residual targets]
    E --> G
    B --> H[Directed graph kernel]
    I[Budget query] --> H
    I --> F
    G --> J[Weighted residual training]
    H --> J
    J --> K[Residual readout]
    H --> K
    F --> L[Add baseline and residual]
    K --> L
    L --> M[Response predictions and held-group metrics]
    M -. proposed Stage B/C .-> N[Predictive uncertainty and calibration]
    N -. proposed Stage D .-> O[Budget allocation decisions]
```

Stage A/A.1 is an offline NumPy CPU experiment using measured responses from previous verified sweeps. Native MLX/JAX belongs to the separate solver ranker / measurement workflow; it is not the backend of this operator training. The production-like v0.7.4 application core is unchanged by this experiment. The earlier v0.8.3 Bayesian readout is a historical experiment; v0.8.5 uses point predictions and does not yet propagate graph-kernel uncertainty.

## 3. Directed graph construction

Source: [graph_encoder_v081.py](../app/graph_encoder_v081.py), functions `graph_input`, `normalizer`, `prepare`.

Visits sharing a location are aggregated. At most 128 unique visit locations are selected by deterministic coordinate ordering (latitude, longitude, source index) and evenly spaced index sampling. Depot locations contribute proximity features; they are not necessarily sampled graph nodes. The input travel matrix remains directed and is not replaced with Euclidean distances.

For each sampled node, the 12 raw features are:

| Feature | Definition |
|---|---|
| visit_fraction | Local visit count / instance visit count |
| log_service_seconds | log1p of summed local service durations |
| local_capacity_pressure | log1p of maximum local-demand / aggregate-fleet-capacity ratio over defined positive capacity dimensions |
| capacity_eligibility | Mean fraction of vehicles passing the local per-visit static capacity check |
| window_fraction | Fraction of local visits with time windows |
| log_window_width_hours | log1p of median finite window width in hours, or zero |
| log_start_proximity | log1p of minimum directed start-depot-to-node travel time, or zero |
| log_end_proximity | log1p of minimum node-to-end-depot travel time, or zero |
| has_start | Whether any start depot is defined |
| has_end | Whether any end depot is defined |
| log_nearest_out | log1p of nearest sampled outgoing travel time |
| log_nearest_in | log1p of nearest sampled incoming travel time |

Capacity eligibility is a feature, not a complete feasibility certificate. Constraint verification remains independent.

Two fixed adjacency matrices are built from the directed sampled travel matrix T: outgoing nearest neighbors in T and incoming nearest neighbors in its transpose. Each row has at most K = 8 neighbors, excluding the self-edge. For selected neighbors, the weight is inversely related to travel time and row-normalized.

```math
A_{\mathrm{out},ij}=\frac{(1+T_{ij}/3600)^{-1}}{\sum_{k\in\mathcal{N}_{\mathrm{out}}(i)}(1+T_{ik}/3600)^{-1}},\quad j\in\mathcal{N}_{\mathrm{out}}(i)
```

```math
A_{\mathrm{in},ij}=\frac{(1+T_{ji}/3600)^{-1}}{\sum_{k\in\mathcal{N}_{\mathrm{in}}(i)}(1+T_{ki}/3600)^{-1}},\quad j\in\mathcal{N}_{\mathrm{in}}(i)
```

```math
A_{ij}=0\quad\text{outside the selected neighborhood}.
```

```math
X_{0,ij}=\frac{X_{\mathrm{raw},ij}-\mu_{\mathrm{node},j}}{\sigma_{\mathrm{node},j}}
```

```math
X=\left[X_0\;\middle|\;A_{\mathrm{out}}X_0\;\middle|\;A_{\mathrm{in}}X_0\right]\in\mathbb{R}^{n\times36}
```

Vertical separators inside square brackets denote horizontal column concatenation, not absolute values or conditioning. Each block has 12 columns, so X has 36 columns.

The two directions are normalized independently, so A_in is not necessarily A_out transposed. A one-node graph has zero adjacency. Feature normalization is fitted only on the relevant training partition. Nodes within a graph are averaged in the normalization statistics; case weights are group-balanced (Section 6). Node and scalar scales have a floor of 0.1.

The sampled graph retains local directed travel information, not full road geometry, terrain, satellite imagery or GPS trajectories. The coordinate-dependent sampling is not generally invariant under arbitrary source-order ties or reparameterizations. This is especially important for Stage A.2: planar ORTEC coordinates must not be relabeled as latitude/longitude.

## 4. Query-conditioned graph kernel

Sources: [graph_neural_operator_v083.py](../app/graph_neural_operator_v083.py) and [loss_film_v085.py](../app/loss_film_v085.py), `forward` functions.

Let n be the number of sampled nodes, h = 12 the hidden width, and d = 16 the latent width.

```math
q(b)=[\log b,\ b-0.625]\in\mathbb{R}^{2}
```

```math
H=\tanh(XW_1+b_1)\in\mathbb{R}^{n\times12}
```

```math
M=\left[H\;\middle|\;A_{\mathrm{out}}H\;\middle|\;A_{\mathrm{in}}H\right]\in\mathbb{R}^{n\times36}
```

```math
U=MW_2\in\mathbb{R}^{n\times16}
```

```math
V_i(b)=\tanh\left(U_i+q(b)W_q+b_2\right)\in\mathbb{R}^{16}
```

```math
z_\theta(G,b)=\frac{1}{n}\sum_{i=1}^{n}V_i(b)\in\mathbb{R}^{16}
```

| Parameter | Shape |
|---|---|
| W1 | 36 × 12 |
| b1 | 12 |
| W2 | 36 × 16 |
| Wq | 2 × 16 |
| b2 | 16 |
| Residual head coefficients | 4 × 16 × 4 |
| Residual head intercepts | 4 × 4 |

The shared graph kernel has 1,068 trainable parameters; the auxiliary residual head has 272, giving 1,340 jointly optimized parameters before FiLM. The final checkpoint readout replaces the auxiliary head; its coefficients are not an additional trainable layer in the prediction function. The ridge baseline is fitted separately.

The map is an empirical integral over the sampled node measure:

```math
\nu_G=\frac{1}{n}\sum_{i=1}^{n}\delta_i
```

```math
z_\theta(G,b)=\int\tanh\left(U_\theta(i,G)+q(b)W_q+b_2\right)\,\mathrm{d}\nu_G(i)
```

The mean is a finite quadrature with equal node weights; it is not integration over the physical surface area or a proof of a limiting continuous operator. Because the budget term is inside tanh, different queries can produce different latent graph fields even for the same input. This is more expressive than using only a fixed pooled embedding, although the budget dependence is still limited by the two query features and shared 16-dimensional latent basis.

A useful local sensitivity expression (for a fixed graph and model) follows directly from the kernel:

```math
\frac{\mathrm{d}q}{\mathrm{d}b}=[1/b,\ 1]
```

```math
\frac{\partial z_\theta}{\partial b}=\frac{1}{n}\sum_{i=1}^{n}\left[(1-V_i(b)^{\odot 2})\odot\left(\frac{\mathrm{d}q}{\mathrm{d}b}W_q\right)\right]
```

This derivative is a mathematical consequence of the implementation, not a measured sensitivity experiment. A continuous prediction in b does not ensure monotonicity, physical feasibility, or calibrated response beyond observed budgets. Even true measured runtime and arm outcomes can vary with execution protocol.

Dense NumPy adjacency and matrix products are used; constructing the sampled travel submatrix costs O(n^2), and dense message passing costs O(n^2 d_h) for hidden/feature width d_h. The kernel evaluates each query using O(n d) additional node activations once U is available. The cap n <= 128 bounds this expense; the full source travel matrix and original OR work can be substantially larger.

## 5. Regime-conditioned residual decomposition (Stage A)

The frozen scalar baseline captures broad effects of instance size, capacity and time-window structure. Its input contains ten features from [algorithm_selector.py](../app/algorithm_selector.py):

```text
log_visits, log_vehicles, log_visits_per_vehicle,
log_capacity_pressure, capacity_heterogeneity,
static_capacity_eligibility, window_fraction, log_window_width_hours,
log_mean_sample_travel_seconds, minimize_vehicles
```

Let s be the fit-standardized scalar vector and c a five-component one-hot encoding of the known source problem type (CVRP, CVRPTW, VRP, VRPTW, TSP). The pooled scalar basis has 15 columns; the regime basis adds 15 columns (one-hot and two budget interactions).

```math
\phi_P=[1,s,\log b,b-0.625,\log(b)s_2,\log(b)s_3]
```

```math
\phi_Q=[\phi_P,c,c\log b,c(b-0.625)]
```

```math
Y^{\mathrm{std}}_{a,b,t}=\frac{Y_{a,b,t}-\mu_{a,t}}{\sigma_{a,t}}
```

```math
Q_{a,b,t}=\phi_Q^\top\beta_{a,t}
```

```math
r_{a,b,t}=Y^{\mathrm{std}}_{a,b,t}-Q_{a,b,t}
```

```math
\widehat{Y}^{\mathrm{std}}_{a,b,t}=Q_{a,b,t}+\eta_{a,t}+z_\theta(G,b)^\top h_{a,t}
```

```math
\widehat{Y}_{a,b,t}=\mu_{a,t}+\sigma_{a,t}\widehat{Y}^{\mathrm{std}}_{a,b,t}
```

Here b is the normalized search budget, s is the standardized scalar feature vector, and c is the regime one-hot vector. The subscripts s₂ and s₃ use Python's zero-based feature indices (`s[2]` and `s[3]`): log visits per vehicle and log capacity pressure, respectively. The symbol r denotes the standardized residual target.

The target mean/scale is fit-only, per arm and target, pooled over training query levels; scale floors are [0.025, 0.025, 0.1, 0.1]. The ridge intercept is not penalized. The baseline is fitted with group-balanced ridge (lambda = 0.01) and then frozen while learning residuals. No scalar-feature shortcut is concatenated to the graph residual head. The residual head still includes an intercept, so a graph-free bias correction is possible. In Stage A, residual targets are computed in-sample from the fitted Q, not from cross-fitted Q predictions.

| Stage A condition | Estimator |
|---|---|
| P | Pooled scalar ridge |
| Q | Regime-conditioned scalar ridge |
| R | Q + fixed random graph kernel with ridge residual readout |
| S | Q + learned graph kernel with ridge residual readout |

Q-P measures the added regime basis; R-Q the addition of random graph features; S-R learning the graph kernel under matched original MSE/ridge readout; S-Q the combined incremental residual. Stage A improved S fit error but did not improve held unserved MAE versus R.

## 6. Weighted Huber objective and parameter learning (Stage A.1)

Group weighting prevents cases in a larger screened group from dominating the objective. With M groups and n_g cases in group g:

```math
w_i=\frac{1}{M n_{g(i)}},\qquad\sum_i w_i=1
```

```math
\alpha_{\mathrm{unweighted}}=[1,1,1,1]
```

```math
\alpha_{\mathrm{weighted}}=\frac47[4,1,1,1],\qquad\frac14\sum_{t=1}^4\alpha_t=1
```

The normalized weight of unserved fraction is four times each auxiliary target's weight. Mean normalization keeps the aggregate weight scale comparable with the original MSE; it does not mean that realized gradient contributions are exactly in this ratio.

The implemented Huber is twice the conventional half-quadratic definition, making its central quadratic identical to MSE. Delta = 1 in standardized residual units.

```math
e=\eta+z_\theta^\top h-r.
```

```math
\rho_{\mathrm{MSE}}(e)=e^2
```

```math
\rho_{\mathrm{Huber}}(e)=e^2,\qquad |e|\leq\delta
```

```math
\rho_{\mathrm{Huber}}(e)=2\delta|e|-\delta^2,\qquad |e|>\delta
```

```math
\frac{\mathrm{d}\rho_{\mathrm{Huber}}}{\mathrm{d}e}=2\mathrm{clip}(e,-\delta,\delta)
```

```math
\mathcal{L}_{\mathrm{data}}=\sum_i w_i\,\mathrm{mean}_{a,b,t}[\alpha_t\rho(e_{i,a,b,t})]
```

```math
\mathcal{L}_{\mathrm{reg}}=0.01\left(\|W_1\|_F^2+\|W_2\|_F^2+\|W_q\|_F^2\right)+\frac{0.01}{16}\|h\|_F^2
```

```math
\mathcal{L}_{\mathrm{FiLM}}=0.01\left(\|\Gamma\|_F^2+\|\mathrm{B}_{\mathrm{FiLM}}\|_F^2\right)
```

```math
\mathcal{L}=\mathcal{L}_{\mathrm{data}}+\mathcal{L}_{\mathrm{reg}}+\mathcal{L}_{\mathrm{FiLM}}
```

The FiLM regularization term is zero for non-FiLM variants.

The baseline Q stays unweighted ridge in every Stage A.1 arm. Only the residual kernel and readout objective change. Bias terms are not penalized. Huber is quadratic near zero and bounds the derivative for large standardized errors; it is not a guarantee that high-risk instances should be ignored or that they are outliers. The primary evaluation uses clipped/rounded unserved MAE, whereas the training loss acts on unrounded standardized residuals.

### Explicit differentiation and Adam

The implementation uses analytic chain-rule derivatives rather than automatic differentiation. For an individual case, let B be the number of training query levels and E the array of residual prediction errors (4 × B × 4).

```math
D_{a,b,t}=\frac{w_i\alpha_t\rho'(E_{a,b,t})}{16B}
```

```math
\frac{\partial\mathcal{L}}{\partial z_b}=\sum_{a,t}D_{a,b,t}h_{a,:,t}
```

```math
\frac{\partial\mathcal{L}}{\partial u^{\mathrm{pre}}_{j,b}}=\frac1n(1-V_j(b)^{\odot 2})\odot\frac{\partial\mathcal{L}}{\partial z_b}
```

Gradients flow through the second kernel and both adjacency multiplications; their transposes appear in the backward pass. Regularization gradients are added explicitly. Kernel matrices use seeded Gaussian initialization scaled by inverse square root of fan-in; biases start at zero. All variants start from the same field and ordinary ridge auxiliary head. Adam uses learning rate 0.005, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8, and a maximum of 400 updates. Seed = 42 + outer fold index. Each iteration is full-batch over the fit cases; no external labels enter the gradient.

### Consistent final readout: weighted ridge and Huber IRLS

At a checkpoint, fix the graph kernel, stack the 17-column design A = [1,z] over cases and training query levels, and refit each of the 16 arm/target outputs separately. Flattened weights repeat w_i/B per query. For output t, D is diagonal with zero at the intercept and one elsewhere.

**Weighted MSE.**

```math
h_{\mathrm{new}}=\left(A^\top WA+\frac{0.01}{\alpha_t}D\right)^{-1}A^\top Wr
```

**Huber IRLS.**

```math
e_j=A_jh_{\mathrm{old}}-r_j
```

```math
\omega_j=\min\left(1,\frac{\delta}{\max(|e_j|,10^{-12})}\right)
```

```math
(W_{\mathrm{robust}})_{jj}=W_{jj}\omega_j
```

```math
\left(A^\top W_{\mathrm{robust}}A+\frac{0.01}{\alpha_t}D\right)h_{\mathrm{new}}=A^\top W_{\mathrm{robust}}r
```

The notation h includes the intercept for this readout. The actual code calls a linear solver instead of explicitly forming the inverse. IRLS starts at ordinary ridge and stops at maximum coefficient change < 1e-9 or after 50 iterations. Exact convergence is not asserted for every fit. The weighting changes the effective slope penalty as well as the data loss, as required by the common regularized objective. The final readout refit and auxiliary head optimization are distinct; the logged auxiliary loss need not equal the final checkpoint objective.

## 7. FiLM: condition the kernel, not just the baseline

The optional Feature-wise Linear Modulation uses the known problem category to modulate U before adding the budget query:

```math
\Gamma,\ \mathrm{B}_{\mathrm{FiLM}}\in\mathbb{R}^{5\times16}
```

```math
\gamma(c)=\mathbf{1}+c\Gamma
```

```math
\beta(c)=c\,\mathrm{B}_{\mathrm{FiLM}}
```

```math
V_i(b,c)=\tanh\left(\gamma(c)\odot U_i+\beta(c)+q(b)W_q+b_2\right)
```

```math
z_\theta(G,b,c)=\frac1n\sum_{i=1}^nV_i(b,c)
```

The notation B_FiLM denotes the original `Beta` modulation matrix (`film_beta` in code), distinct from the scalar-baseline coefficients. Both modulation matrices are initialized to zero, so the starting field matches the non-FiLM kernel. This adds 160 parameters (1,500 total joint kernel/head parameters). The shared network can specialize by problem regime while preserving parameter sharing. It does not infer the problem class; c is input metadata. At current sample size the empirical FiLM results are mixed, so there is no established advantage from this extra capacity.

| Stage A.1 label | Residual kernel | Objective/readout |
|---|---|---|
| R | Fixed random | MSE/ridge, original control |
| S | Learned | MSE/ridge |
| T | Learned | Weighted MSE/weighted ridge |
| U | Learned | Weighted Huber/Huber IRLS |
| V | Learned + FiLM | MSE/ridge |
| W | Learned + FiLM | Weighted Huber/Huber IRLS |

Fixed400 contrasts T-S (weights), U-T (Huber), V-S (FiLM), W-U (FiLM conditional on Huber) test changes under a common update count. Comparing U with R is a comparison of complete estimators, not an isolated learned-kernel ablation: R retains the old readout loss. A stage-zero U checkpoint also uses a refitted Huber readout even though its kernel remains random.

## 8. Training and leakage control

The Dataset v3 manifest contains 258 admitted cases; 183 training cases (179 screened groups) plus 27 new evaluation cases are measured for this experiment. The other 48 admitted development/EU exploratory cases are not used for this fit/evaluation protocol. There are 210 measured cases and 3,360 arm-budget observations in total. Each outer fit has about 151 screened groups; reserved calibration groups and old outer-test groups remain excluded.

For each of five outer folds and each budget mode:

1. Use the original frozen all-new fit IDs. Split groups inside the fit only, by deterministic SHA256 ranking within each group regime signature; singleton strata remain in inner train. The observed inner train/validation group counts are 124/28, 123/28, 123/28, 123/28, 122/28.
2. Recompute normalizers and Q on inner train only. Run S/T/U/V/W up to 400 updates. At steps 0,25,...,400 refit the readout and score inner-validation group-balanced unserved MAE at training query levels.
3. Select the earliest checkpoint attaining the smallest inner-validation MAE. No outer-test, new evaluation or reserved calibration labels are used for checkpoint selection.
4. Restart from the same seed and fit normalizers, Q, kernel and readout on the full outer fit. Save the selected-step and fixed400 models from the same full training trajectory. The original R is the S step-zero random kernel with ordinary ridge readout.
5. Evaluate the completed estimators on old OOF and new evaluation separately.

Full mode trains/evaluates all four levels; held-75% mode trains on 25/50/100% and evaluates at 75%. The internal step selection in sparse mode never accesses 75% labels. The two modes test budget interpolation as well as held-group transfer. The protocol runs 100 trajectories and 40,000 Adam updates (including full fixed400 runs); it is checkpoint selection rather than actual early termination to save compute. There are 850 inner checkpoint scores (50 selections × 17 checkpoints).

## 9. Metrics and results

The primary group-balanced normalized unserved MAE, calculated per case then averaged by group, is:

```math
\widehat{N}_{i,a,b}=\mathrm{rint}\left(\mathrm{clip}(\widehat{Y}_{i,a,b,\mathrm{unserved}},0,1)N_i\right)
```

```math
N^{\mathrm{true}}_{i,a,b}=\mathrm{rint}(Y_{i,a,b,\mathrm{unserved}}N_i)
```

```math
\mathrm{MAE}_i=\mathrm{mean}_{a,b}\frac{|\widehat{N}_{i,a,b}-N^{\mathrm{true}}_{i,a,b}|}{N_i}
```

```math
\mathrm{MAE}_{\mathrm{group}}=\frac1M\sum_g\mathrm{mean}_{i\in g}\mathrm{MAE}_i
```

Here N_i is the number of visits in case i; the count formulas index only the unserved target. The four-target standardized MSE and raw transformed-target MAE are distinct diagnostics. Runtime is log transformed, so its error is not seconds. There is no monotonicity or feasibility projection on the full four-target output; the unserved count is clipped and rounded for the primary metric.

### Stage A.1 — selected checkpoints

Full budget group-balanced MAE (%):

| Condition | Fit | Old OOF | New evaluation |
|---|---:|---:|---:|
| R | 8.3729 | 12.8504 | 10.7953 |
| S | 7.7639 | 13.1814 | 10.8759 |
| T | 7.5224 | 12.7295 | 10.3378 |
| U | 7.2038 | 12.1232 | 10.2292 |
| V | 7.8409 | 13.0795 | 10.8148 |
| W | 6.7309 | 12.5028 | 10.9934 |

Held-75% interpolation group-balanced MAE (%):

| Condition | Fit (training levels) | Old OOF (75%) | New evaluation (75%) |
|---|---:|---:|---:|
| R | 8.4557 | 12.7202 | 10.6569 |
| S | 7.8607 | 13.0459 | 10.5874 |
| T | 7.2523 | 12.8097 | 10.2155 |
| U | 6.9346 | 12.2269 | 10.2794 |
| V | 7.9479 | 12.9395 | 10.5856 |
| W | 6.7953 | 12.2271 | 10.7192 |

Relative improvement of selected U against original R:

| Mode | Old OOF MAE | Relative improvement | New evaluation MAE | Relative improvement |
|---|---|---:|---|---:|
| full | 12.8504% → 12.1232% | 5.66% | 10.7953% → 10.2292% | 5.24% |
| interpolation | 12.7202% → 12.2269% | 3.88% | 10.6569% → 10.2794% | 3.54% |

The 74 old OOF cases represent 70 screened groups; the new cohort has 27 groups evaluated under five fitted models. The new cohort metric averages five fold-level means; this is not 135 independent evaluations.

The selected U improves both held cohorts in both modes versus original R. For Full U, fixed400 fit/old/new MAE is 6.3968/12.8309/10.9465%; selected-step fit/old/new is 7.2038/12.1232/10.2292%. Thus more in-sample fit is not always better held performance. In Full mode selected U has the lowest held MAE among the selected conditions; T fixed400 gives lower new-cohort MAE and T selected gives lower new held-75% MAE. FiLM is not consistently beneficial. The selected U also worsens full new four-target standardized MSE (0.654955 versus R 0.647930), so the improvement is objective-specific, not all-target dominance.

Checkpoint counts in the recorded experiment: 39/50 below 400, median 100. A zero-step selection is valid; a weighted readout can improve without learning the kernel. These observations motivate a matched weighted-Huber random control.

### Latent spectrum and effective dimensionality

Source: [operator_scaling_v084.py](../app/operator_scaling_v084.py), `spectrum`.

For a fixed query, center the case-by-latent matrix Z across cases and compute singular values s_j. Participation Ratio (PR) is an effective dimensionality statistic:

```math
\lambda_j=s_j^2
```

```math
\mathrm{PR}=\frac{(\sum_j\lambda_j)^2}{\sum_j\lambda_j^2}
```

```math
\mathrm{PC1}_{\mathrm{fraction}}=\frac{\max_j\lambda_j}{\sum_j\lambda_j}
```

Zero total variance is reported as PR = PC1_fraction = 0. Latent spectra use centered raw latent coordinates; standardized target/residual spectra are differently scaled and should not be directly equated. Full selected U has mean PR 1.940063 fit, 1.663611 old and 2.182580 new, versus R 1.864104, 2.308979 and 2.072465. A 16-dimensional output need not have 16 effective degrees of freedom. U's old PR is lower than R's even while its MAE is lower, so increasing PR alone is not the objective.

### Evidence and limitations

The prior Stage A.1 archive audit recorded 41 passing tests, seven matched input hashes, 50 checkpoint selections, 23,328 case-condition predictions and 1,226,112 scalar target comparisons; primary MAE recomputation error was zero. Report SHA256: `1896780d935edabd783f3495afc7a47bf9c57679cabc1ec3c13a1cc5f6b30f41`. See the [technical log](../logs/v0.8.5.md) for scope and exact aggregate results. This explanation uses those recorded results and has not independently retrained or reverified routes.

The evidence is exploratory: both held cohorts were already exposed, the base seed is single, the existing rankers are not fully cross-fitted, and grouping is a conservative dependence screen rather than a proof of independent customers. No confidence interval or causal identification of the kernel effect is established. Performance can change across source distribution, hardware, route solver or replay budget. No actual adaptive allocation gain, calibrated predictive interval or production readiness is claimed.

## 10. Stage A.2 and subsequent integration

Before attributing the improvement of U to learned graph structure, add two controls under the same standardized targets, group weights, loss and readout: (i) a fixed random graph kernel with weighted-Huber IRLS and (ii) a declared graph-free weighted-Huber residual model. Preserve the original R/S/T/U and frozen historical splits, report matched contrasts with selected and fixed budgets, and lock external data roles before examining new measured outcomes. Increasing source diversity can confound sample-size effects; report both separately and do not count repeated budgets as independent cases. These controls are prospective; this document does not implement them.

Stage A.2a inventory implementation already exists ([external-data protocol](external_dataset_v085.md)); actual source adaptation, additional measured responses and retraining remain pending. The current 183 training cases are not replaced. No external data is acquired or admitted by this documentation commit.

The longer-term integration is to use the operator's response predictions as conditional inputs to uncertainty modeling (Stage B), calibrated intervals/scenarios (Stage C), and verified budget-allocation replay (Stage D). The older Bayesian selector should not be assumed to be an already calibrated uncertainty model for the new robust residual operator. Uncertainty in the learned representation, measurement noise and distribution shift must be distinguished. All actual route plans remain subject to independent constraint replay.

### Economic rationale: portfolio selection under a compute budget

The portfolio is deliberately designed to compare heterogeneous optimization algorithms and recommend the best independently verified candidate, rather than assume a single solver is optimal for every routing instance. In a production environment, running every arm to its maximum budget for every planning request can be economically inefficient: cloud instance charges, resource occupancy and decision latency are costs of obtaining a recommendation. The upper-level decision is therefore how much computation to allocate to each solver, while the lower-level decision is how to allocate vehicles and construct routes under hard logistics constraints.

**Current experimental budget.** A replay evaluation is one candidate-route replay after capacity pruning (see [neural search contract](neural_search.md)). Ranking, feature extraction, capacity-rejected checks and independent final verification are not counted as replay evaluations. The frozen maximum per arm is 1,000,000; the measured fractions 0.25, 0.50, 0.75 and 1.00 correspond to 250,000, 500,000, 750,000 and 1,000,000 evaluations. This cap is a reproducible search-work proxy, not a measure of FLOPs, elapsed time, CPU/GPU utilization or monetary expenditure. Equal caps need not produce equal actual work or cost.

For example, comparing four arms at their full standalone caps permits 4,000,000 evaluations in total. A shared cap of 1,000,000 permits either uniform allocation (250,000 each) or an illustrative adaptive allocation (250,000 / 0 / 250,000 / 500,000). Both shared allocations have the same nominal cap; the latter does not by itself demonstrate better solutions or lower instance charges. Relative to running all four at full cap, the shared cap is 75% smaller, not necessarily 75% cheaper. Zero allocation means an arm is skipped, not that the current operator predicts its response at b = 0; the implemented query domain is [0.25, 1.0].

**Hierarchical optimization.** The existing lower-level solver uses Objective B: lexicographically minimize unserved visits, vehicle count when required by the source, and travel time. The operator predicts four outcomes (including algorithm runtime), but this is multi-output response learning, not an implemented four-objective Pareto optimizer. Weighted Huber coefficients prioritize prediction errors and are not business utility weights. The intended upper-level selector uses the response distributions to allocate search resources and then compares feasible, independently verified candidates.

```math
B_{\max}=1{,}000{,}000
```

```math
b_a=\frac{\text{allocated evaluations for arm }a}{B_{\max}}
```

```math
\sum_a B_{\max}b_a\leq B_{\mathrm{eval}}
```

```math
b_a\in\{0.25,0.50,0.75,1.00\}\quad\text{(measured grid)}
```

```math
b_a=0\quad\Longrightarrow\quad\text{arm skipped; no candidate}.
```

Here B_eval is the total allowed replay evaluations and B_max is the current full standalone arm cap.

**Prospective cloud-cost extension (not implemented).** For dedicated, independently billed resources, a possible per-arm cost model is:

```math
C_a(b_a)=p_{\mathrm{CPU}}T_{\mathrm{CPU},a}(b_a)+p_{\mathrm{GPU}}T_{\mathrm{GPU},a}(b_a)+C_{\mathrm{IO},a}(b_a)+C_{\mathrm{other},a}(b_a)
```

```math
C_{\mathrm{total}}=C_{\mathrm{setup}}+C_{\mathrm{selector}}+C_{\mathrm{verify}}+\sum_a C_a(b_a)
```

```math
C_{\mathrm{total}}\leq B_{\mathrm{cost}}
```

Here prices and resource times must use compatible billing units. On shared or concurrently billed instances the actual billing intervals and allocation of shared overhead must be modeled to avoid double counting; end-to-end latency is not necessarily the sum of arm runtimes. The current log-runtime target is measured algorithm time, not separate billable CPU/GPU time or a cloud-price estimate. Extending the model requires resource telemetry, hardware and concurrency metadata, actual billed instance prices, and cost calibration.

For a fixed problem, a prospective marginal return on additional compute for the primary target is:

```math
m_a(b)=-\frac{\frac{\mathrm{d}}{\mathrm{d}b}\mathbb{E}[\mathrm{unserved\_fraction}_a(b)]}{\frac{\mathrm{d}C_a(b)}{\mathrm{d}b}}
```

This represents expected reduction in unserved fraction per incremental monetary unit where the cost derivative is positive and both response and cost derivatives are reliable. Finite differences on measured budget levels may be preferable; neither monotonicity nor derivative accuracy is currently established. Per-arm marginal returns alone do not solve the portfolio problem because joint response uncertainty and the best-of-portfolio selection rule matter.

The practical research goal is to retain or improve verified logistics quality under a resource or monetary ceiling, not merely to maximize the number of solver evaluations. Stage B/C uncertainty modeling and calibration and Stage D verified allocation replay are prerequisites to evaluating this goal for the new operator. A future AIOps/FinOps feedback loop could record actual resource usage, instance charges, latency and verified solution quality, and update the cost model under controlled validation. Cost-aware allocation, Pareto/risk-sensitive decision policies and monetary savings remain proposed extensions; no production deployment, cloud-cost reduction or adaptive advantage is claimed by this documentation.

## 11. Implementation map and reproducibility

| Module | Relevant functions |
|---|---|
| [graph_encoder_v081.py](../app/graph_encoder_v081.py) | graph_input, group_weights, normalizer, prepare |
| [graph_neural_operator_v083.py](../app/graph_neural_operator_v083.py) | budget_features, init, forward, normalize |
| [operator_experiment.py](../app/operator_experiment.py) | scalar, target, budget, FULL/SPARSE/HELD |
| [algorithm_selector.py](../app/algorithm_selector.py) | FEATURES, targets |
| [regime_residual_v085.py](../app/regime_residual_v085.py) | categories, design, ridge, fit_residual, fit, predict, metrics |
| [loss_film_v085.py](../app/loss_film_v085.py) | weights, loss_terms, forward, loss_grad, head_fit, split_inner, choose_step, train, run |
| [operator_scaling_v084.py](../app/operator_scaling_v084.py) | pinned input loading, validate_plan, spectrum |
| [Stage A tests](../tests/test_regime_residual_v085.py) | ridge, gradient, held-label invariance, role rejection, group weights |
| [Stage A.1 tests](../tests/test_loss_film_v085.py) | Huber, FiLM identity and derivatives, inner split, tie break, readout, Stage A parity, sparse label invariance |

Run instructions and input pins remain in [loss_film_v085.md](loss_film_v085.md). Use the versioned log and manifest for quantitative claims. This explanation is documentation only; it changes neither the executable model nor the frozen dataset.
