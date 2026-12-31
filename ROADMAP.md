# Research roadmap

| Phase | Goal | Gate |
|---|---|---|
| 0 | Read-only audit of historic code and generated map dependencies | Historical baseline recorded |
| I-A | Regenerate representative isolated ESQ and RF field maps; numerical and provenance checks | Draft PR for scientific review; no downstream runs |
| I-B (accepted) | Recovered optimized ESQ geometry, static two-gap RF, fringe and native mesh diagnostics | Review voltage definitions and selected support before replacing any legacy input |
| I-C (in review) | Independently optimize realistic finite ESQ multipoles with physical aperture constraint; signed RF native-grid derivative validation | Scientific review of mesh sensitivity and candidates; no production changes |
| II (proposed) | Validate nonuniform lattice assembly, local interpolation and variable integration steps, including gaps/drifts | Separate validation and acceptance criteria |
| III (proposed) | Verify reduced-order longitudinal and transverse envelope models against analytic/reference cases | Separate review |
| IV (proposed) | Bounded comparison with self-consistent Warp simulations | Explicit authorisation; no full PIC now |

Phase I-A accepted for regenerated representative cases. Phase I-B accepted for its historical geometry and static calibration scope; see [calibration report](validation/phase1b/REPORT.md). Phase I-C complete for review; see [constrained optimization and RF report](validation/phase1c/REPORT.md). Historical map identity and choice of downstream dimensional scale remain open; the rejected mesh must not be treated as converged.
