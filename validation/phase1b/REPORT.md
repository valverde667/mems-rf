# Phase I-B — historical geometry and static calibration (31 Dec 2026)

**Issue #3 | scientific review gate | No particle stepping or legacy-code changes.** Phase I-A is accepted only for its representative isolated geometry, pinned `80bc0ed5f8f08fae502d7245f3fc78bde375d8fd`. Historical baseline `403266998f1ae511f1aea7e241015fe66d40e8fd` remains read-only. This stacked branch recovers the intended optimized ESQ geometry and static two-gap RF configuration. Five bounded static solves completed. The historical ESQ coefficient is corroborated for the recovered geometry; the RF coefficient is not supported by the recovered static normalization. Do not replace production maps or calibrations pending review.

## 1. ESQ: recovered physical geometry

`reduced_models/multipole_analysis/esq_field_analysis.py` defaults to nominal aperture radius 0.55 mm, R/rp=1.304, lq/rp=1.264 (radius 0.7172 mm, nominal length 0.6952 mm), ±400 V, four alternating quads, d=3 mm, original chopped `Mems_ESQ_SolidCyl` imported from `esq_geo.py`. The same constructor appears in the self-consistent utility. The scalar aperture argument is stored but not enforced by the constructor. Original literal rod center expression for the chopped cylinder is fixed at 1.27 mm; the interior face of the rod is therefore at 1.27−R=0.5528 mm. This is the **clear radius**, or 1.1056 mm diameter, 2.8 µm larger in radius than nominal. The 2.6 mm chopping box preserves the inner circular arc; the outer cut is at 1.3 mm. Actual Warp CSG ray queries at 0.1 µm spacing bracket the analytical clearance in all four axes at the rod center and both copper planes. 5 µm transverse occupancy maps show no positive/negative overlap on these planes; adjacent full-cylinder surface spacing estimated from center distance minus diameter is 0.36165 mm (chopping cannot reduce that clearance).

The copper frame outer/inner dimensions are 3.0/2.9 mm, copper z thickness 35 µm, prongs 0.2×0.2 mm connecting top/bottom at one bias on the left copper plane and left/right at opposite bias on the right. Rod length includes four copper thicknesses (0.8352 mm); nominal cell length is distinct. The historical rod-fraction parameter is printed/recorded but not passed to the constructor. The unused assertion that aperture is fixed does not establish measured geometry. For Phase I-A, R=0.374 mm yields 0.896 mm clear radius with this same positioning, not the intended 0.55 mm. The large difference in gradients is explained by that geometry change, not a scaling correction imposed after the fact. CSG samples are not a fabricated-device metrology claim.

[Conductor geometry](results/esq_actual_conductors.pdf) (orange positive, blue negative, dashed nominal aperture). Preserve the constructor, do not change geometry or coefficients in legacy code.

## 2. ESQ calibration

MRBlock3D, transverse periodic, z Dirichlet zero, mgtol 1e−8, dx=dy=10 µm, dz≈65.002 µm; original four-quad z domain 0–26.7808 mm, 300×300×412. The isolated optimized comparator uses the first-quad geometry centered at 0 with the same margin d=3 mm and spacing, 300×300×103. No conducting wall installed by the historical default driver. One-cell Ex(dx)/dx retained alongside origin-subtracted and centered differences.

| Case | Actual clear radius (mm) | Peak gradient per magnitude of one pole bias (m⁻²) | Integrated gradient / bias (m⁻¹) | Effective length (mm) |
|---|---:|---:|---:|---:|
| Phase I-A representative | .8960 | 1.942919e6 | 2,987.10 | 1.53743 |
| I-B isolated optimized | .5528 | 6.408804e6 | 9,280.25 | 1.44805 |
| I-B four-quad, first | .5528 | 6.392260e6 | 9,251.62 | 1.44732 |
| I-B four-quad, second | .5528 | 6.412072e6 | 9,280.39 | 1.44735 |
| I-B four-quad, third | .5528 | 6.412062e6 | 9,280.38 | 1.44735 |
| I-B four-quad, fourth | .5528 | 6.428612e6 | 9,309.02 | 1.44808 |

The historical `6.40e6` is compatible with the one-pole ±V convention (isolated +0.138% relative, four peaks −0.121% to +0.447% relative). Taking pole-to-pole voltage 2V would halve the coefficient. Ideal estimate 2/rp²≈6.61e6 m⁻² is only a sanity check, not a fit target. The isolated optimized peak is 2.56352e9 V/m² at ±400 V. Centered versus legacy profile relative L2 7.10e−6, reflected rotation symmetry 2.49e−14, four-quad centered residual 6.81e−6. The original four-quad layout is reproduced; comparison with isolated controls tests neighboring geometry, not a formal independent ESQ mesh convergence study. Longitudinal boundary and mesh differ from Phase I-A, but actual aperture/rod geometry and magnitude of the optimized result explain the large prior mismatch. No archived original field arrays exist in the repository; compatibility does not prove an exact historical artifact identity.

## 3. RF static two-gap normalization

Original `gap_field_function.py` (same wafer routine as `mems_full_sim.py`): 0.7 mm wafer, 2 mm clear gap, annulus radii .55/.75 mm, 3 mm cell and four prongs. Original positioning based on 7 keV Ar, f=13.06 MHz, phases −π/2 and −π/3 gives centers 3.520011 and 11.733369 mm, four wafer biases 0,+5000,+5000,0 V. Exact root domain −16 mm through second center+10 mm, transverse ±1.7 mm with L4 symmetry (actual root coordinates +quadrant), periodic xy and zero Dirichlet z. Root 100×100×755, dx=17 µm and dz=49.97797 µm; two local z refinements ×3 surrounding each gap. Fine comparison 150×150×1510. The original scraper is not a field conductor. We extract the static solution immediately after generate, before any particles are created or advanced; original driver exported arrays after particle tracking, hence exact archival identity cannot be asserted. `Vscale=1.0901` cancels in `Vgset=Vg/Vscale` and `E_DC=Vg/(gap_width*Vscale)`; static wafer bias is 5000 V, not 5450.5 V. No time-dependent synchronous energy-gain calculation or PIC was performed.

Exact source crop `fit_function_to_gap_field.py`: find last index with z≤mean(gap centers), exclude that index via slice, find first and last |E|≥0.001 times peak, retain inclusive indices, center at first gap, source takes absolute values. Code cutoff is 0.1% (comments variously say .001% or 1%); preserve signed counterpart before magnitude. Original filenames/normalization are not blindly inferred. Base window local [−2.427544,+2.370341] mm, 97 samples. Root global integral zero to numerical precision because grounded ends and opposite lobes.

| Quantity | Historical two-gap base | Finer | Phase I-A centered differential comparator |
|---|---:|---:|---:|
| Peak field (MV/m) | 2.286053 | 2.291123 | 2.29093 |
| Magnitude of integral (V) | 4,977.663 | 4,978.202 | 4,778.942 |
| Effective length (mm) | 2.177405 | 2.172822 | 2.086028 |
| Peak/applied 5000 V (m⁻¹) | 457.2106 | 458.2246 | 458.1859 |
| Peak/selected lobe integral (m⁻¹) | 459.2623 | 460.2311 | 479.3800 |
| Legacy 657.3317×L_eff | 1.431277 | 1.428265 | 1.37121 |

Historical first lobe signed integral −4977.663 V, sampled potential drop −4977.676 V, relative mismatch 2.65e−6. It captures 99.55% of applied electrode voltage. Finer root peak changes +0.222%, area +0.0108%, effective length −0.2105%, root interp profile relative L2 0.002145. If Vg is applied electrode voltage, the coefficient 657.3317 m⁻¹ is inconsistent with the measured ~457.21. If Vg means prescribed integrated lobe voltage, legacy factor produces **43.13% excess** integrated voltage for base (42.83% finer). If it means synchronous energy gain, that additionally involves RF phase and transit time and is not settled by a static map. Do not silently choose a convention or modify the coefficient. The original numerical provenance of 657.3317 and 1.0901 is not established. Note that the Phase I-A differential 2.29093 MV/m comparator represents a different isolated, differential field, not the original two-gap bias topology.

One additional exact base solve records actual child native mesh nodes rather than only interpolated query traces; root fields/potentials and refined query traces are bitwise identical to the original base. Each child has 157 native points, dz=16.65932398 µm; actual first child extent [2.191982,4.790836] mm (requested [2.320011,4.720011] mm), second [10.388369,12.987224] mm. Native integrals −4722.837854 V and +4723.806402 V agree with native potential drops (roundoff); relative L2 difference versus root interpolation ~0.235% each. A **diagnostic only** hybrid integral using native nodes inside requested region and root samples outside is −4979.427484 V (+0.03545% magnitude vs root crop); no new stitching algorithm or candidate merged mesh is used by production.

## 4. Fringe support and numerical stitching

- ESQ isolated threshold support at 0.1% peak: [−2.957588,+3.087592] mm, threshold interpolation [−3.015200,+3.148014] mm; native endpoints 0.12094% and 0.13280%; excluded absolute area ~1004.62 V/m (0.0271% of full integral), interpolating cutoff crossing adds 343.45 V/m (0.00925%). Full isolated domain endpoints exactly zero due to grounded boundaries. Four-quad signed profile naturally changes sign between alternating elements; retained per-quad partition at midpoint has nonzero small residuals and does not imply individual field truncation is exact. The phase I-A domain was much shorter, so its endpoint analysis should not be transferred to the optimized geometry.
- RF first-gap cropped endpoints 0.11019% and 0.10692% of peak, not exactly the threshold/zero; excluded absolute first-half area 11.649 V (~0.234%), linearly interpolated threshold crossing extends to [−2.458583,+2.385079] mm adding only 0.1094 V (~0.0022%). Fine crop endpoints 0.10563% and 0.10253%, excluded 11.254 V. Midpoint first-gap-side field is −2.685e−5 of peak base and −4.51e−8 fine; geometric midpoint is not imposed as exactly zero.
- Hard attachment to zero drift creates a finite jump even if omitted integrated area is tiny: base RF jumps 2519.0 and 2444.3 V/m; normalized jump/dz diagnostic 22.05 and 21.39 m⁻¹ using the native ≈50 µm root interval (not the production derivative). For ESQ normalized jumps/dz 18.61 and 20.43 m⁻¹ at ≈65 µm. A finer grid increases a derivative spike from the same nonzero jump; truncation, physical fringe overlap and nonuniform derivative error are distinct. These are diagnostics of sampled support and hypothetical zero extension, not a new production discretization. Phase I-A cropped differential endpoint ~2.28%, larger than recovered two-gap endpoint. Preserve fine native active-element/fringe resolution and coarse drift mesh; next separate review should choose patch support and boundary handling, test integrals and `dE/dz` on actual nonuniform steps. No smoothing, interpolation-based production input substitution, or global mesh redesign.

## 5. Reproducibility and review gate

- Static harness `solve_calibration.py`, historical source and driver SHA in per-case manifests, generator revisions `dacf1e4` (first four) and `763a3c4` (native repeat), full raw signed profiles, CSG masks, normalized candidate exports, solver geometry, mesh, boundary settings, exact input hashes, resource and log hashes in `results/`. Warp 5.0 ARM64 source 2b87a1f05ad82e24fbfe6a686789720408983db6, binary SHA ba985aa9cb4e5fa2881a0559dbfaaa213662e3d3106ea3c46703e037a30a285e; Python 3.11.8, NumPy 2.3.2, SciPy 1.16.0, Matplotlib 3.10.3; zero steps. Total static solve 100.023 s, total measured solve-driver wall 101.444 s, peak RSS 3.030 GB (four-quad), five successful solves, no failed solve. Initial Mac disconnection occurred after all computation; analysis was continued without rerunning a field solve.
- Reproduction from branch root, existing Warp env activated (or set PY to its Python). Use fresh output directories. First four cases used generator at `dacf1e4`; current generator is equivalent for no `--native` (only native option added). `raw_sha256` per manifest verifies saved array bytes, not expectation of bitwise-identical re-solve across builds.
```bash
PY=/path/to/warp/environment/bin/python
for case in esq_single esq_four rf_two rf_two_fine; do
  mkdir -p outputs/phase1b/attempts
  MPLBACKEND=Agg "$PY" validation/phase1b/solve_calibration.py "$case" "outputs/phase1b/$case" > "outputs/phase1b/attempts/$case.log" 2>&1
done
MPLBACKEND=Agg "$PY" validation/phase1b/solve_calibration.py rf_two outputs/phase1b/rf_two_native --native > outputs/phase1b/attempts/rf_two_native.log 2>&1
MPLBACKEND=Agg "$PY" validation/phase1b/analyze_calibration.py outputs/phase1b outputs/phase1b/new_review
"$PY" validation/phase1b/test_archive.py --results-dir outputs/phase1b/new_review -v
"$PY" validation/phase1a/test_archive.py --results-dir validation/phase1a/results -v
```
- Seven numerical screens passed. Nine distinct independent regression tests passed (18 executions: I-A 4/4 committed archive and 4/4 reanalysis; I-B 5/5 primary generated artifacts and 5/5 alternate analysis-only regenerated results). Independent archive tests evaluate geometry and aperture, signed gradient and normalized arrays, exact historical midpoint/threshold and signed integral/potential drop, native child fields/root replay, mesh comparison and checksums. Both test entry points accept explicit `--results-dir` including fresh generated outputs; Phase I-A default committed archive remains unchanged, and Phase I-A reanalysis from prior raw profiles passed without a field solve. Results are review candidates only.
- Figures: [actual conductor CSG](results/esq_actual_conductors.pdf), [calibration profiles](results/calibration_profiles.pdf), [RF threshold and native nodes](results/rf_support_and_native.pdf). The red/blue conductor masks are samples, not CAD fabrication verification.

**Recommendation:** adopt the corroborated optimized ESQ *geometry provenance* for the next scientific review; do not substitute maps into consumers until the PI approves the exact voltage convention and support. Historical RF coefficient discrepancy is robust to tested mesh refinement; clarify intended Vg definition and historical derivation before choosing a scale. No full PIC, lattice/stitching changes, or merged branches. Review Issue #3 and the stacked draft PR before beginning Phase II.
