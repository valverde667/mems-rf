# MEMS-RF research context

This project modernizes Nick Valverde's doctoral compact RF micro-electromechanical systems accelerator modeling code. The historical code includes Warp electrostatic geometry/field extraction, reduced-order longitudinal and transverse KV envelope models, matching scripts, and self-consistent particle simulations.

Phase I-A is deliberately isolated from particle and lattice development. The missing field arrays are computational outputs, not missing source. Regeneration from documented original geometry is possible; without archived array bytes, their precise historical provenance and calibration cannot be assumed.

We retain fine longitudinal sampling where fields are significant and coarse sampling in long drifts. In future work, investigate a field-local interpolation/integration treatment and analytic longitudinal drift propagation separately from the legacy assembly; transverse drift integration must still retain emittance and space-charge terms. No redesign is part of the present phase.
