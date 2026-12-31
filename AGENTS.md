# MEMS-RF research instructions

- Treat historical branch `next` and pinned commit `403266998f1ae511f1aea7e241015fe66d40e8fd` as read-only reference material. Use dedicated review branches and do not merge without Nick's approval.
- Scientific validity, transparent provenance, and reproducibility take precedence over agreement with historical results. Distinguish exact source reproduction from a regenerated representative geometry or new numerical comparator.
- Preserve original Warp geometry, particle and KV envelope equations unless a later reviewed task explicitly authorizes changes. A static field solve is not a PIC run.
- Preserve dense sampling in active elements/fringes and lower resolution in field-free drifts. Do not globally refine the lattice, discard native samples, or silently smooth stitch boundaries.
- Log source revisions, environment, geometry, boundary conditions, voltages, units, mesh, normalization, numerical checks, timings, failure attempts, and file hashes.
- Stop after the authorized phase; report unresolved assumptions honestly. Do not reuse a historical dimensional scale factor merely because an array has a compatible filename.
