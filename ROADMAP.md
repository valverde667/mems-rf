# Research roadmap

| Phase | Goal | Gate |
|---|---|---|
| 0 | Read-only audit of historic code and generated map dependencies | Historical baseline recorded |
| I-A | Regenerate representative isolated ESQ and RF field maps; numerical and provenance checks | Draft PR for scientific review; no downstream runs |
| I-B (proposed) | Review selected geometry, voltage definitions, and calibrated field-map inputs; compare archived data if available | Approval before replacing any legacy input |
| II (proposed) | Validate nonuniform lattice assembly, local interpolation and variable integration steps, including gaps/drifts | Separate validation and acceptance criteria |
| III (proposed) | Verify reduced-order longitudinal and transverse envelope models against analytic/reference cases | Separate review |
| IV (proposed) | Bounded comparison with self-consistent Warp simulations | Explicit authorisation; no full PIC now |

Phase I-A is complete for review of the regenerated representative cases. Historical map identity and choice of downstream dimensional scale remain open; the rejected mesh must not be treated as converged.
