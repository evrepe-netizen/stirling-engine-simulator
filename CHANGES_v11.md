# Stirling Engine Simulator — v11 changes

Drop-in replacement for `app.py`, `physics_v10.py`, `optimization_v10.py`, `animation_v10.py`.
`requirements.txt` and `assets/` are unchanged.

## Adiabatic model removed
- `physics_v10.py`: `_adiabatic_rhs`, `adiabatic_cycle`, `adiabatic_cycle_match_pressure`
  and the `scipy.integrate` import removed. `simulate()` accepts only `model='schmidt'`.
  Q_miss always uses the kinematic shuttled-mass estimate (the m_e branch was adiabatic-only).
- `optimization_v10.py`: `rerank_top_candidates_adiabatic` removed; Stage 2 and the named
  designs (Stages 3–4) are selected with the Schmidt model, with the heat budget and α as
  hard constraints.
- `app.py`: "Schmidt vs Adiabatic" tab, all "Stage N Validation — Schmidt vs Adiabatic"
  sections, the Adiabatic sheet in the Excel export and all adiabatic text removed.
- `animation_v10.py`: title only ("Gamma Stirling Cycle — qualitative visualization").
  The gas colour still swings with pressure as a visual cue; it is not a model result.

## Bugs fixed

1. **Shuttle loss ×1000 inside the optimizer** (`optimization_v10.py`, `_to_physics_params`)
   `gap` was always multiplied by 1e-3, but the app already passes it in metres
   (0.00025 m → 2.5e-7 m). With the shuttle loss on, every candidate needed ~200 kW
   of heat. Now only values that are clearly in mm (> 0.01) are converted.

2. **Optimization used different losses from the main tabs** (`app.py`)
   15 hard-coded `dict(..., shuttle=False)` replaced by the sidebar `losses_flags`.
   This was the cause of Q_in = 581.6 W in the main tab vs 382.4 W in the comparison
   table for the same geometry (difference = shuttle loss, 199.2 W).

3. **Heat budget was a soft penalty** (`optimization_v10.py`, `_score`)
   Power was scaled by Q_max/Q_req, so an over-budget design could outrank a feasible
   one. Now any design above the budget ranks below every feasible design.

4. **Comparisons mixed models** (`app.py`)
   "Prototype 1 vs Prototype 2" compared a Schmidt baseline with an adiabatic optimum,
   and the Stage 2 scatter plotted an adiabatic point over a Schmidt cloud.
   Every comparison table now evaluates each design with both models and the current
   loss settings (`eval_design`), and the scatter uses Schmidt values throughout,
   with rejected candidates shown separately.

5. **Stale baseline** — `st.session_state['baseline']` was frozen at first page load;
   it is now refreshed on every run.

6. **Default power-piston stroke** 65.6 → 61.6 mm (capstone report and drawings).

7. **Shuttle loss in Stage 4** — the effective shuttle diameter now scales with the
   displacer bore, so the loss stays consistent when D_displacer is optimized.

## Wording
"Prototype 1 / 2" → "Baseline (sidebar inputs)" / "Stage 2 design".

## Verification (Air, 1 bar, 873/300 K, 10 Hz, all losses on, Schmidt)
- Baseline: M = 0.856 g, W = 7.567 J, P_brake = 15.23 W, Q_in = 576.0 W, η = 2.64 %
  (matches the capstone report).
- Stage 2, Coarse-Fine, α ≤ 1.2, Q_in ≤ 1500 W: D_power 111 mm, S_power 63.3 mm, φ 94°,
  regen Ø54 × 50 mm, wire 2.5 mm, porosity 0.827, ε_reg 0.40 →
  P_brake 163.94 W, η 11.08 %, Q_in 1480.1 W, M 0.919 g.
- Streamlit AppTest: app loads; Stage 2, Stage 3 and Stage 4 run with no exceptions.

## Known limitations (not changed)
- Stage 2 optimum sits at the lower bound of regenerator length (50 mm) with ε_reg ≈ 0.45;
  the result is sensitive to the NTU model and the h_reg = 300 W/m²K calibration.
- Schmidt lumps the heater and cooler loops at the log-mean temperature (as in the report).
- The shuttled mass used for Q_miss is a kinematic estimate, M·V_swe/(V_swe+V_swc+V_dead).
