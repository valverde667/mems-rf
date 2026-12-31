# Phase I-A: isolated field-map reproduction (31 Dec 2026)

**Review gate:** Issue #1. Seven static Warp solves completed, one mesh attempt rejected. Ten numerical screening checks passed on successful cases. No particle advancement, no lattice/physics changes, no exact-historical-replay claim. The maps are suitable for reviewing the regenerated geometries; the legacy downstream calibration factors are **not** validated for them.

## Source and environment

- MEMS-RF baseline `403266998f1ae511f1aea7e241015fe66d40e8fd` (`next`). The original checkout contains untracked historical simulation output and was left intact; all work is in a separate worktree/branch `research/phase1a-reproduction`.
- Warp modernized source `2b87a1f05ad82e24fbfe6a686789720408983db6`, installed Warp 5.0 ARM64; binary SHA-256 `ba985aa9cb4e5fa2881a0559dbfaaa213662e3d3106ea3c46703e037a30a285e`. Existing PyGist checkout `a3601a80aeccc2e63ece23c603281d689cb67576`; GUI plotting is not used.
- Python 3.11.8, Forthon 0.10.9, NumPy 2.3.2, SciPy 1.16.0, Matplotlib 3.10.3, pandas 2.3.1; Apple Silicon Mac with 64 GiB memory. Exact versions, binary and generator hashes and runtime per solve in `results/*_manifest.json`.
- All successful solves: Warp MRBlock3D, Dirichlet z end faces, periodic transverse faces, solver mgtol 1e-6, zero particle steps. Raw `.npz` archives contain 1-D signed SI profiles and local z coordinates (not full 3-D field volumes). No historical array values were fabricated.

## Geometry and numerical settings

**ESQ.** Use the isolated guarded example in `reduced_models/multipole_analysis/esq_geo.py` directly: `Mems_ESQ_SolidCyl`, chopped rods and original opposite-polarity copper/prong structures, physical z center 0, plus/minus 100 V references (50 V linearity check), argument rp=0.55 mm, actual R=0.68*rp=0.374 mm, nominal lq=0.7 mm, copper_zlen 35 µm and cell 3 mm. The script's unused pole_rad=0.415 mm is not the instantiated radius. The geometry's rod location is determined by the original class; rp is an argument, not a separately verified fabricated aperture. The box is ±1.5 mm in x/y/z. Baseline 150×150×400 and alternate refinement 200×200×600. This is distinct from the four-quad configuration of `esq_field_analysis.py` and the doublet in `esq_field_testing.py`. Those scripts establish the one-cell gradient export convention; they do not establish the archived consumer geometry.

**RF.** Use the exact `create_wafer` function in `reduced_models/mems_full_sim.py` (also present in `gap_field_function.py`), extracted as a function AST so importing the unguarded driver cannot launch PIC. Two original 0.7 mm wafers, center spacing 2.7 mm, gap 2 mm, rin/rout 0.55/0.75 mm, original 3 mm square copper frame and prongs. Center 0, left grounded/right +5 kV for the historical first-gap polarity. Representative isolated box ±6 mm in z (not the historical full two-gap lattice), original transverse ±1.7 mm and fourfold symmetry, baseline root 100×100×240 (effective dx=dy=17 µm, dz=50 µm), refined 150×150×360 (dx=dy≈11.33 µm, dz≈33.33 µm); original local z refinement factor 3 over requested ±1.2 mm. Warp adjusts transverse extent for symmetry; sampled root and child-query traces are stored separately. Direct differential-bias control uses −2.5/+2.5 kV; half-amplitude check uses 0/+2.5 kV. Static applied potentials, no time evolution or transit-time factor.

Compatibility changes are only a new headless wrapper and modern NumPy/SciPy quadrature; no edits to conductor formulas, baseline scripts or solver. Warp receives clean argv because it parses arguments itself. A historical plotting stop and unguarded particle driver are bypassed by calling the original geometry function, not by deleting guards or stepping particles.

## Results

| Quantity | Baseline | Successful finer mesh | Change |
|---|---:|---:|---:|
| ESQ peak signed dEx/dx (V/m²) | 1.94291871e8 | 1.94164142e8 | −0.066% |
| ESQ signed integrated gradient (V/m) | 298709.65 | 298386.97 | −0.108% |
| ESQ effective length (mm) | 1.53743 | 1.53678 | −0.042% |
| RF raw central lobe peak magnitude (MV/m) | 2.29093 | 2.26958 | −0.932% |
| RF raw oriented lobe integral (V) | 4841.90 | 4844.48 | +0.053% |
| RF differential lobe integral (V) | 4778.94 | 4776.17 | −0.058% |
| RF differential effective length (mm) | 2.08603 | 2.10486 | +0.903% |

Effective length is the integral of the magnitude of the relevant signed gradient or oriented RF lobe divided by its peak magnitude. We retain signed integrals separately and compare composite trapezoid with Simpson quadrature.

ESQ estimators: legacy Ex(dx,0,z)/dx versus central difference relative L2 = 8.20e-6. Subtracting the on-axis field as in the isolated example before division agrees with the central difference at 1.29e-8. One-cell x-gradient is positive for the chosen polarity. Half-voltage field rescaled by 2 agrees at 1.44e-14 relative L2. Ordinary z reflection of x-gradient has 9.86% relative L2 error, consistent with the opposed prong orientations on the two wafer faces; the relevant rotated/reflected symmetry Gx(z) = −Gy(−z) agrees at 3.64e-5 (fine mesh 1.73e-14). Do not symmetrize the archived x-gradient. Axis transverse residual is at most 0.0356 V/m. Ends have zero gradient by the Dirichlet faces.

RF: the first wafer polarity makes center Ez negative. The full signed integral is 0 V to rounding because both z boundaries are grounded; it is **not** the accelerating voltage. The central lobe is oriented by −Ez and a contiguous 0.1% of peak cutoff, not by taking abs over the return field. Its signed area 4841.90 V agrees with the sampled potential rise 4843.46 V (0.0322%). This lobe reaches the −6 mm box boundary, so it is not a defensible centered isolated patch. Raw central-region reflection mismatch is 0.759%, full-domain mismatch 86.3%; the common-mode component and return field matter. Axis transverse fields are zero. Half-voltage replay relative L2 = 2.52e-10. Child-query vs root interpolation differences 0.118% baseline, 0.0678% fine.

For a centered candidate, use the differential component of the same symmetric-domain electrostatic problem: phi_diff(z)=[phi(z)−phi(−z)]/2, Ez_diff(z)=[Ez(z)+Ez(−z)]/2. This separates the common-mode excitation and is **not smoothing or reconstruction of a missing historical map**. The independent −2.5/+2.5 kV solve agrees with the reflected differential field at 0.0935% relative L2 and potential at 0.0574%; direct differential reflection mismatch 0.182%. The differential lobe on the root mesh is entirely interior, ±1.5 mm at the 0.1% cutoff. Oriented integral 4778.94 V and sampled potential rise 4781.05 V agree to 0.0441%. The directly solved comparator gives 4779.10 V (same window). The integrated voltage is ~95.58% of the electrode bias difference, not automatically 5 kV.

The two successful resolutions provide a **bounded mesh sensitivity check**, not an asymptotic convergence proof. The initial ESQ refinement 180×180×480 reported a zero multigrid error but NaN electrostatic energy and failed the finite-profile/shape gate. Its log is retained and no map accepted. The cause has not been established; the alternate mesh worked without tolerance or geometry changes. More arbitrary meshes or solver changes are outside this review.

## Normalization and legacy scaling: decision required

- ESQ legacy `prepare_quad_inputs` scales a peak-normalized shape by Vq * 6.40e6. The regenerated isolated geometry yields 1.94292e6 (V/m²)/V relative to the magnitude of **one** electrode bias, versus 6.40e6 assumed. The historical coefficient would overstate the regenerated peak by a factor 3.294. The archived coefficient might represent a different aperture/rod design; these numbers do not establish a historical bug.
- RF legacy `Vscale=1.0901` appears in `Vg=5 kV*Vscale`, but `Vgset=Vg/Vscale` and `E_DC=Vg/gap_width/Vscale` cancel it in the static solve and reference DC field. The original 5 kV electrode bias is retained, not multiplied by the factor. Its historical justification remains unverified. The later consumer multiplier 657.3317 m⁻¹ maps a peak-normalized field to E(z)=657.3317 Vg f(z); for our centered candidate it gives 1.37121 V integrated per requested volt, i.e. 37.12% high if Vg signifies the desired integral. Physical peak scaling at applied bias is 458.1859 m⁻¹, while scaling to desired **integrated** voltage requires 1/L_eff=479.3800 m⁻¹ (these are distinct). Neither the historical 657.3317 nor 1.0901 transfers automatically. Do not replace legacy factors or feeds until the geometry and Vg convention are approved.
- Candidate arrays `normed_esq_gradient.npy`, `normed_esq_z.npy`, `normalized_iso_Ez.npy`, `normalized_iso_z.npy` use exactly the consumer filenames and shape/units convention (positive peak-normalized profile, meters relative to physical element center). The RF export is the verified differential component; raw lobe shape is separately archived as `rf_raw_lobe_*.npy`. These files are in the review directory, not installed into historical consumer paths. Choosing the appropriate dimensional scale and field-support model is a Phase I-A review decision.

## Nonuniform lattice contract

`Lattice.build_lattice` in `matching/matching_utility.py` inserts coarse drift samples with `arange(...,res)` and appends native translated field patches with their original sampling; it aligns zeros in the other field channel. The historical global preliminary array is superseded by the assembled segments. `adv_particle` uses actual successive coordinate differences; `calc_lattice_kappa` differentiates on the assembled nonuniform mesh and notes interface spikes. Retain native coordinates, segment boundaries, drift spacing, and field support. Later compare legacy stitching against local interpolation with variable step and analytical longitudinal drift propagation, retaining KV emittance and space-charge in transverse drift. No changes to these routines have been made, no globally dense lattice created.

## Reproduction and resource ledger

Run from the review checkout using the pre-existing Warp interpreter; `WARP_PYTHON` points to the installed Python 3.11.8 environment. Run each static solve in a fresh process; each original attempt was capped at 240 s. Fresh output directories prevent overwrites.

```sh
export WARP_PYTHON=/path/to/warp-venv/bin/python
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/outputs/reproduction/mpl-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p outputs/reproduction
"$WARP_PYTHON" - <<'PYRUN'
import pathlib, subprocess, sys
d = pathlib.Path("outputs/reproduction")
for element, level in [("esq","base"),("rf","base"),("esq","half_voltage"),
                       ("rf","fine"),("rf","half_voltage"),("esq","fine_alt"),
                       ("rf","differential")]:
    key = f"{element}_{level}"
    with (d / (key + ".log")).open("xb") as log:
        subprocess.run([sys.executable, "-u", "validation/phase1a/solve_field.py",
                        element, level, str(d/key)], stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=240)
PYRUN
"$WARP_PYTHON" validation/phase1a/analyze_fields.py outputs/reproduction outputs/reproduction_results
"$WARP_PYTHON" -m unittest discover -s validation/phase1a -p 'test_*.py'
```

Successful solve time total 63.60 s; measured successful child wall intervals total 74.12 s (including import/source extraction/field retrieval and output). Peak process RSS 2.36 GB (2.20 GiB). The discarded mesh was separately bounded; its exact elapsed time was not captured. Seven successful profiles and eight attempt logs are archived. Original local path prefixes are redacted and terminal line padding trimmed from committed logs only; raw log hashes are in `summary.json` and originals remain in ignored outputs. The initial generator for ESQ/RF baseline and failed mesh is commit `f13d7de97800a4cd51a2170e83b06675d5f1b5b8`; alternate refinement/half-voltage revision `8199b268d245e54b92e89722cfae06df7af9971d`; differential comparator revision `1ed892a7784ad4171f9299dbd5ff70bcce6a82f9`. All generator file hashes are tied to the respective run manifests, not assumed identical.

See [raw signed profiles and symmetry](results/field_profiles.pdf), [normalized shapes](results/normalized_profiles.pdf), and [summary and checksums](results/summary.json). Screening thresholds (0.1% gradient symmetry, 0.2% voltage/differential replay, 1% potential identity, 3% mesh peak/area) are provisional engineering screens, not new formal scientific tolerances. Four independent archive regression tests passed, exercising direct quadrature, hashes, normalizations, paired comparison and mesh checks without rerunning Warp. The replay command intentionally does not repeat the failed mesh; its original log is part of the committed review archive.

**Review requested:** accept the representative isolated ESQ geometry or specify the original intended rod/wafer variant; choose the RF differential-mode patch and desired-voltage vs applied-bias convention; authorize an explicit later change to scale coefficients only after decisions. Do not merge or run particles before review.
