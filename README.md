# 6180_finalproj_v2

**copied everything to new repository to fix merge error

This is the repository containing all of our code for our final project in ESE 6180, Learning for Dynamics and Control. The majority of our code is written by us; however, the code for a pendulum that we reference in our experiments is from a public GitHub repository. The reference is here:

```python
Code downloaded from: http://codebeats.net
by: "Tomás Jaramillo Quintero"
License: This code is under a Creative Commons Attribution 3.0 Unported License
License URL: http://creativecommons.org/licenses/by/3.0/
```

And the repository is at this link: `https://github.com/thecodebeatz/pendulum-simulation.git`. We use this code from the repository and adapt it in `pendulum/model.py` to work for our specific pendulum setup following the inverted pendulum example in Strasser et. al. This `model.py`file is the main file used in the reusable code, `safedmd/safedmd_pipeline.py`, and in the notebook.

Our simulations can be fully run in the notebook `full_experiment.py`, including both the SafEDMD and DAgger simulations. Most of our results are produced there. We also generated some extra figures for the report and for the presentation, and those files are located in the `safedmd_forfigures`folder at the root.

For easy reference, here is some relevant information about the model setup and parameters we selected:

**Plant** (pendulum code)

- θ̈ = (g/L) sin θ − b·ω + u/(m L²), θ measured from upright. g, L from `pendulum/diff_angles.py`; m = 1.0
- b = 0.01 (model default is 0.1, we overrode it), zero-order hold, Δt = 0.01 s, RK4 with 10 substeps
- Data region X = [−2, 10]², input set U = [−10, 10], probing input ū = 1
- Prototype defaults (Δt = 0.05, b = 0.1, X = [−0.8, 0.8]×[−2, 2]) are NOT used for the reported results

**Model**

- Reduced dictionary Φ̂(x) = [θ, ω, sin θ], Φ̂(0) = 0 (no constant)
- Bilinear surrogate z⁺ ≈ A z + B₀ u + u B̃ z, fit by least squares
- d = 6000 i.i.d. uniform states per input level (u = 0 and u = ū, separate batches, 12,000 total)
- Successor noise ξ ~ U[−0.01, 0.01]² on measured successors (training only)

**SafEDMD design**

- Assumed c_x = c_u = 3e-4, same as paper
- Δ_Φ two-step: pre-step Q̃_z = −I, s̃_z = 0, r̃_z = 1/rt_pre (rt_pre ∈ {1, 100}, last feasible kept), then Q_z = −P⁻¹/‖P⁻¹‖₂, s_z = 0, r_z = 2.5
- Certified set {V ≤ c*}, c* = min(1, 0.999 · min over ∂X of V)
- Controller u = L P⁻¹ z / (1 − L_w z / λ)

**Measurements**

- 12 start points at V = 0.95 c* (bisection along rays), T = 1500 steps, converged if ‖x_T‖ < 1e-2
- c_x, c_u: max ratios over 5000 states in the certified set, u ~ U[−10, 10] for c_u (noise-free test data)
- Input saturation: SafEDMD section 8c clips to ±U; DAgger rollouts are unclipped (guard |u| ≤ 100). EδISS analysis: [state which]
- EδISS estimate: n_pairs = 300, T = 150, seed 8; deviation check n_ic = 300, T = 150  [reconcile with report]
- TV(μ_train, μ_κ) lower bound = 1 − μ_train({V ≤ c*})

**DAgger**

- Iteration 0 = SafEDMD design; 6 iterations (3 for the paper-recipe run)
- Per iteration: [40 rollouts × 400 steps], start states uniform on the iteration-0 certified set, exploration u = κ(x) + η, η ~ N(0, 1)
- Aggregation keeps D₀; joint least squares on [z, u, uz]
- Plain: fit on all data, X = [−2, 10]². Local: fit only inside X_dep = [−1, 1]×[−2, 2] (595 D₀ samples), certified set measured on X_dep
- Redesign: search r_z ∈ {0.1, 0.5, 2.5} × pre-step radii, keep feasible design with largest certified set; keep previous controller if none feasible
- Designs at assumed c = 3e-4; data-verified design (9d) uses measured constants × 1.05, repeated until the used constants cover the re-measured ones

**Seeds**: set_seed(0) for data and SafEDMD, 1 for DAgger and error constants, 3 for verification starts, 8 for EδISS estimation
