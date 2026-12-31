# Research log

## 31 Dec 2026 — Phase I-A field-map regeneration (in review)

- Issue #1 authorized. Verified baseline `403266998f1ae511f1aea7e241015fe66d40e8fd` and installed Warp 5.0 on the M4 Max. Separate worktree on `research/phase1a-reproduction`; historical `next` unaffected.
- Traced isolated geometry and actual legacy consumption: peak-normalized field shapes and separately applied empirical 6.40e6 and 657.3317 coefficients. Preserved native nonuniform lattice strategy and all original physics.
- Seven static successful solves, one rejected ESQ fine mesh (NaN); alternate successful resolution, half-amplitude replay and direct RF differential comparison. No PIC steps. Bounded solver time 63.60 s for successes, peak RSS 2.36 GB. The original raw RF single-bias lobe reached a boundary; differential comparator independently confirmed a centered, interior lobe.
- Ten numerical screening checks passed. New representative geometry calibration does not reproduce legacy constants. Data, checksums, resource logs and PDF plots archived in [Phase I-A results](validation/phase1a/results/). Original failed solve/log retained. An analysis-only serialization attempt failed due to NumPy bool encoding and was corrected without altering any solver output.
- [Review report](validation/phase1a/REPORT.md) documents the nominal vs actual geometry, sign/normalization, symmetry, mesh sensitivity, raw and differential conventions, and unresolved historical provenance. No changes to lattice, underlying particles, KV equations, solver algorithms, or historical branches. Stop pending scientific approval.

## 31 Dec 2026 — Phase I-B historical geometry and calibration (in review)

- Phase I-A scientific acceptance limited to representative geometry; Issue #3 authorized on stacked branch from `80bc0ed5f8f08fae502d7245f3fc78bde375d8fd`.
- Recovered original optimized chopped ESQ geometry; actual CSG clear radius 0.5528 mm versus nominal 0.55 mm (I-A geometry actual 0.896 mm). Isolated optimized coefficient 6.408804e6 m^-2 per magnitude of one pole bias, within 0.138% of historical 6.40e6; original four-quad peaks within 0.45%. No historical artifact identity claimed.
- Recreated original static two-gap RF bias topology. Peak/applied bias 457.2106 m^-1, peak/integrated lobe voltage 459.2623 m^-1; historical 657.3317 would yield 43.13% excessive integrated voltage if Vg denotes prescribed voltage. Finer mesh corroborates discrepancy. Synchronous voltage interpretation still requires scientific review.
- Quantified actual fringe support, crop endpoints, native refined nodes and signed potential-drop identities; preserve nonuniform fine active-element/coarse drift strategy. No change to historical coefficients or production stitching.
- Five static solves (100.023 s solver; 101.444 s driver wall; peak 3.030 GB); zero PIC steps. Seven screens passed. Nine distinct independent tests, all 18 executions passed across committed/prior reanalysis and newly generated/alternate analysis directories. Mac disconnected after computation; all results preserved and analysis replayed without additional field solves.
- [Phase I-B report](validation/phase1b/REPORT.md), raw arrays, figures, exact configurations, checksums and resource logs. Stop for scientific review before choosing voltage conventions or integrating any new field maps.
