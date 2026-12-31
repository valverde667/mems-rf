# Phase I-C — constrained ESQ multipoles and signed RF derivatives

31 Dec 2026 | Scientific review; **no production changes or particle stepping**. Accepted Phase I-B baseline `0291f0b6f6a858061c618ea4082b5842a2433cb1`.

## Executive conclusion

The independent long-rod benchmark gives R/rp = 1.145094 (historical 1.145). The finite, realistic isolated ESQ gives tested near-bore minima around **1.301 (literal legacy geometry)** and **1.289 (fixed 0.55 mm aperture)** on the jointly refined mesh. The literal result is close to the historical 1.304, but the literal constructor varies the true aperture as R changes. These are sampled/interpolated, finite-mesh minima, not mesh-independent optima. Axial resolution and grid registration matter markedly. The RF derivative irregularity tracks the moving refinement interfaces, whereas broad physical fringe structure survives refinement and the two-gap cancellation is preserved. No smoothing, map substitution or calibration change is proposed.

## 1. Multipole method and analytical benchmark

Reference: Nicholas A. Valverde, *Ion Accelerator Applications, Compact RF Linear Architectures and Machine Learning for Real-Time Tuning and Optimization*, Michigan State University (2024), [dissertation §§5.4.1–5.4.2, pp. 54–65](https://pa.msu.edu/graduate-program/current-graduate-students/Valverde%20thesis.pdf). Use the aperture-scaled complex-field expansion of Eqs. 5.4–5.6: Ex − iEy = Σ (An − iBn)(w/rp)^(n−1), w = x + iy, nominal rp = 0.55 mm. Integrate signed transverse fields in z over the entire isolated element, including fringes, with Simpson quadrature, divided by effective length. Interpolate the integrated fields onto circles and Fourier-project signed An and Bn, n = 1…14; angular nodes are uniformly spaced without duplicate endpoint. Normalize by A2, not the absolute value of an individual component. The objective is |A6/A2|; signed zero crossings are also retained. Primary circle radius 0.53 mm, 1024 samples, linear interpolation; inner circles 0.385, 0.440, 0.495 mm, 256/2048 samples and cubic interpolation are independent sensitivity checks. The nominal reference radius is constant even as the literal actual aperture changes. Integrating alternating ESQs together would cancel the desired signal; only one finite ESQ per solve was used.

Analytical mixed normal/skew polynomial and nonconstant longitudinal-envelope tests verify the extraction to near roundoff. Independent regression computes the complex spectrum from the saved grids using real sine/cosine quadrature and SciPy grid interpolation. The exact infinite-length limit was implemented as a 2D planar Laplace problem in Warp XZ (computational z stands for physical y; cylinders aligned along the invariant Y direction), 400 V pole bias and opposite polarity, grounded outer transverse boundary. Two thin 3D periodic trials did not converge and are excluded, rather than treated as benchmarks.

At 5 µm transverse spacing and ±3 mm box, signed ratios at 1.145 and 1.146 are +1.84252e−5 and −1.77572e−4 respectively; linear interpolation gives 1.145094. At 1.145, the 10 µm result is +1.07680e−5, and the 5 µm ±4 mm result is +1.8355e−5. Higher orders at the 5 µm best sample: A10/A2 ≈ −0.0122121 and A14/A2 ≈ −0.00197617. This independently reproduces the dissertation's reported long-rod optimum.

## 2. Geometry and feasible parameter range

Retain 3 mm cell width (±1.5 mm), nominal rp = 0.55 mm, nominal element length 1.264 rp = 0.6952 mm, rod length 0.8352 mm, ±400 V bias, 35 µm copper, 3.0/2.9 mm outer/inner frame dimensions and 0.2 × 0.2 mm prongs. Vacuum is the historical modeling assumption; dielectric and fabrication effects are outside this scope.

- **Literal:** unchanged legacy chopped-cylinder constructor, center c = 1.27 mm, true bore radius c−R. For true clear radius ≥0.55 mm, R≤0.72 mm, so nominal ratio ≤1.30909. Sweep 0.8–1.309.
- **Fixed:** center c = R+0.55 mm; explicitly clip the isolated cylinders at the same physical half-width of 1.3 mm. Preserve original frame/prong CSG; R≤0.75 mm (dissertation constraint, ratio ≤1.36364). Sweep 0.8–1.36. This is an independent comparator, not an edit to the legacy constructor.
- Verify all sampled finite geometries by 0.1 µm axial-ray brackets at mid-plane and both copper planes, 10 µm polarity masks, zero opposing-polarity sampled overlap, positive analytic adjacent-cylinder separation sqrt(2)c−2R, and same-polarity rod/prong overlap. Clip gives 0.15 mm clearance to the opposing frame's 1.45 mm inner edge. Prongs span 1.25–1.45 mm, overlap the corresponding clipped rod and touch the frame at an ideal face only. At the exactly negative −1.45 mm face, Warp's open-surface predicate returns zero although adjacent interior samples establish intended continuity. The regression initially flagged this and now explicitly distinguishes the analytic butt face from the adjacent interiors; no fabricated-contact resistance or finite-volume frame overlap is demonstrated. The sampled range is not claimed to be the entire manufacturing feasible domain.

## 3. Finite optimization and uncertainty

Near-bore linear-interpolated zero-crossing estimates from the signed sweep (15/10/7.5 µm transverse; base z spacing ≈64.38 µm; joint refinement z spacing ≈32.50 µm):

| Mesh | Literal nominal R/rp | Fixed R/rp |
|---|---:|---:|
| 15 µm xy | 1.294384 | 1.248645 |
| 10 µm xy | 1.297005 | 1.272068 |
| 7.5 µm xy | 1.296330 | 1.275771 |
| 7.5 µm xy + refined z | 1.301299 | 1.289135 |
| Joint-grid bracket | [1.301, 1.309] | [1.289, 1.295] |

The final direct jointly refined runs, completed before the Mac disconnected, are the best sampled candidates. Values are direct measurements, not the interpolated roots.

| Quantity | Literal R/rp=1.301 | Fixed R/rp=1.289 |
|---|---:|---:|
| Rod radius (mm) | 0.71555 | 0.70895 |
| Actual clear radius (mm) | 0.55445 | 0.55000 |
| Pole center (mm) | 1.27000 | 1.25895 |
| Adjacent full-cylinder surface separation (mm) | 0.36495 | 0.36252 |
| A6/A2 | +9.40968e−5 | +1.62998e−5 |
| A10/A2 | −0.00630371 | −0.00704917 |
| A14/A2 | −0.000478310 | −0.00101941 |
| Maximum relative skew / forbidden terms | 3.23e−14 / 3.24e−14 | 3.23e−14 / 3.24e−14 |
| Peak gradient per one pole bias (m⁻²) | 6.371342e6 | 6.479970e6 |
| Effective length (mm) | 1.447001 | 1.442337 |
| Peak grid E (MV/m) at ±400 V | 9.25107 | 9.25034 |

The grid peak near sharp edges depends on resolution and is not an independently established breakdown limit. The 6th order objective is not a global optimization of all aberrations: higher allowed terms remain at both samples. Literal optimum is close to benchmark 1.304 but uses slightly enlarged actual aperture. Fixed aperture gives a lower tested optimum. Report approximate ratios and actual sampled brackets; do not assign more physical precision than mesh and interpolation studies justify.

[Signed optimization curves](results/esq_optimization.pdf) · [Absolute objective](results/esq_absolute_objective.pdf) · [Spectrum](results/esq_spectrum.pdf) · [Polarity masks](results/esq_geometry.pdf).

### Sampling, axial resolution and extent

For joint-grid linear interpolation, the four circle radii give roots 1.301299–1.301464 (literal) and 1.289135–1.289387 (fixed). At base z resolution, the corresponding root spreads are much larger, 1.296330–1.301960 and 1.275771–1.290768. The interior circles' jointly refined linear and cubic projections agree closely. The outermost circle cubic check remains sensitive: root 1.301824 literal and 1.285437 fixed (the latter has a different bracket). At the two direct candidates, near-bore ratios for 256, 1024, 2048 angles are respectively (9.38917, 9.40968, 9.40323)e−5 and (1.61654, 1.62998, 1.63045)e−5. The independent trapezoid near-bore values are +1.55269e−4 and +5.42648e−5; inner radii agree substantially more closely with Simpson. These support a small nonzero achievable leading multipole, without claiming exact cancellation.

Holding 10 µm xy, changing z from ~64.38 to 32.5 µm changes A6/A2 at literal 1.30 from −9.3394e−4 to +6.6506e−4 and fixed 1.27 from +2.6589e−4 to +1.8936e−3. Extending z from ±3.3476 to ±4.3476 mm without keeping spacing/registering the same grid gives +2.5885e−3/+4.7308e−3. Extending instead to ±4.37763 mm at original spacing gives −9.3229e−4/+2.6646e−4. Grid alignment and discretization are the dominant observed longitudinal sensitivities, not far-field truncation. This tests integration extent with field solve domain changes; no arbitrary fringe cutoff was applied in the multipole integration.

## 4. RF signed-field derivative diagnostic

Preserve the simultaneous complete 0,+5000,+5000,0 V four-wafer model, not two isolated single gaps. Analyze the full signed root and child maps archived in I-B. One additional fine native capture was necessary to compare true refined grid nodes to child queries. All original saved fine arrays replay exactly; the extraction code is unchanged. Mark requested vs actual child refinement boundaries and both extraction intervals. Use native differences, ordinary numerical derivatives on the root and query arrays, and interpolation comparisons; no filtering.

| Diagnostic | Base | Fine |
|---|---:|---:|
| Total signed integral (V) | 0 | 2.27e−13 |
| Field antisymmetry relative L2 | 0.003583 | 0.000581 |
| Derivative even symmetry relative L2 | 0.010145 | 0.000394 |
| Midpoint field / peak | −2.303e−5 | +1.170e−6 |

Root coarse/fine E relative L2 is 0.2144%; derivative 0.7573%. Potential-difference identity agrees to near roundoff. Child native-to-query linear interpolation of E is exact to roundoff; differentiation after interpolation reproduces the query derivative. Interior native-gradient vs query discrepancy is ~3.55e−5 relative; base vs fine native derivative over common intervals ~5.78%/5.67% for gaps 1/2, reduced to 2.89%/2.85% excluding four outer native intervals. Those latter discrepancies are not strict convergence to a specified tolerance. Base gap-1 actual native boundaries [2.191982,4.790836] mm have native edge derivatives −0.249/+0.293 GV/m² versus root −1.901/+2.216; fine actual edges [2.266949,4.765847] mm still show similarly localized anomalous edge derivatives. The requested child range [2.320011,4.720011] mm differs from both. The abrupt derivative feature follows the numerical interface, while broad signed fringes and gap-center cancellation are physically expected. Do not smooth the underlying field.

**Convergence caveat:** the additional fine root solve replayed archived arrays exactly but its logged residual 1.407e−2 exceeded the requested 1e−6 at the iteration limit; child residuals were ~3e−7. Tested coarse/fine agreement and potential symmetry are strong checks, but the fine root cannot be described as strictly solver-converged. Any accepted future production RF map needs a separately approved convergence/calibration decision, including the previously unresolved synchronous voltage convention. This investigation does not resolve that caveat or authorize a different field derivative/stitch.

[Full signed RF field and derivative](results/rf/rf_full_signed_derivative.pdf) · [Native and interpolated derivative diagnostics](results/rf/rf_native_derivative.pdf) · [Machine-readable metrics](results/rf/rf_derivative.json).

## 5. Reproducible record and computational resources

56 converged static ESQ cases (802.633 s summed solver, 825.623 s summed driver wall, peak RSS 3.159 GB); one exact-replay fine native RF case (37.858 s solver, 38.011 s wall, peak RSS ~3.029 GB, root residual caveat above). Total accepted-for-analysis 57 static cases, 840.491 s summed solver and 863.634 s summed wall; concurrent work makes elapsed clock time distinct. Five rejected ESQ attempts retained: two periodic 3D infinite trials (1.601/25.588 s solver, residual 1.241/0.02467) and three initial finite 10 µm trials stalled at default cycle limit; their exact times unavailable. Retried the finite cases with 400 maximum cycles without changing the 1e−8 actual residual criterion. All 56 accepted ESQ results meet that original criterion. A planar pilot had a post-save print comparison error, corrected without re-solving the complete field. No PIC steps.

Environment: Warp 5.0 (binary SHA256 ba985aa9cb4e5fa2881a0559dbfaaa213662e3d3106ea3c46703e037a30a285e), macOS arm64, Python 3.11.8, NumPy 2.3.2, SciPy 1.16.0. Per-case manifests contain geometry, mesh, residual, source and full array checksums, software, performance and all signed normal/skew spectra; compact aperture fields and actual masks support independent processing. Full vacuum arrays remain local in ignored outputs, not GitHub. [Aggregate ESQ results and failed-attempt ledger](results/esq_summary.json).
From branch root with Warp environment active, replay an accepted individual manifest into a fresh output directory:
```sh
python validation/phase1c/reproduce_case.py validation/phase1c/results/literal_1.301_d7.5_z32.5/manifest.json outputs/replay_literal
python validation/phase1c/test_archive.py --results-dir validation/phase1c/results -v
```
For full analysis, run analyze_esq.py with the campaign root containing solves/ and solver logs and a fresh results directory. Run analyze_rf.py with the archived I-B source and explicit fine native source; see script CLI. All six independent archive tests passed on the freshly generated final results: analytic fields/projection, static checksums and convergence, physical aperture/contact/gradient, independent spectrum, bracket, RF topology and exact native replay. Historical Phase I-A/I-B artifacts, original physics, coefficients, map consumption, and nonuniform active-element/drift discretization are untouched. Stop for independent review.
