"""Bounded isolated electrostatic solves; never imports or steps a PIC driver."""
import argparse
import ast
import hashlib
import importlib.metadata as md
import json
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("element", choices=["esq", "rf"])
parser.add_argument("level", choices=["base", "fine", "fine_alt", "half_voltage", "differential"])
parser.add_argument("output", type=Path)
args = parser.parse_args()
if args.level == "differential" and args.element != "rf":
    parser.error("differential comparator is RF-only")
# Warp parses process CLI arguments when imported.
sys.argv = [sys.argv[0]]

import numpy as np
import warp as wp

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()

def axis_indices():
    x, y, z = (np.array(a, copy=True) for a in
               (wp.w3d.xmesh, wp.w3d.ymesh, wp.w3d.zmesh))
    ix, iy = np.argmin(abs(x)), np.argmin(abs(y))
    assert np.isclose(x[ix], 0, atol=1e-13) and np.isclose(y[iy], 0, atol=1e-13)
    assert np.all(np.diff(z) > 0)
    return x, y, z, ix, iy

start = time.monotonic()
mm = 1e-3
fine = args.level in ("fine","fine_alt")
half = args.level == "half_voltage"
args.output.mkdir(parents=True, exist_ok=False)
wp.package("w3d")
wp.w3d.bound0 = wp.dirichlet
wp.w3d.boundnz = wp.dirichlet
wp.w3d.boundxy = wp.periodic
wp.f3d.mgtol = 1e-6
if args.element == "esq":
    # Exact isolated example in the guarded __main__ of esq_geo.py.
    source = ROOT / "reduced_models/multipole_analysis/esq_geo.py"
    sys.path.insert(0, str(source.parent))
    from esq_geo import Mems_ESQ_SolidCyl
    V = 100.0 / (2 if half else 1)
    wp.w3d.xmmin = wp.w3d.ymmin = wp.w3d.zmmin = -1.5 * mm
    wp.w3d.xmmax = wp.w3d.ymmax = wp.w3d.zmmax = 1.5 * mm
    wp.w3d.nx = wp.w3d.ny = 200 if args.level == "fine_alt" else (180 if fine else 150)
    wp.w3d.nz = 600 if args.level == "fine_alt" else (480 if fine else 400)
    wp.w3d.l4symtry = False
    solver = wp.MRBlock3D()
    wp.registersolver(solver)
    geometry = Mems_ESQ_SolidCyl(0.0, V, -V, chop=True)
    geometry.set_geometry(rp=0.55*mm, R=0.68*0.55*mm, lq=0.7*mm)
    wp.installconductor(geometry.generate())
    geo = {"type":"Mems_ESQ_SolidCyl", "center_m":0., "V_left_V":V, "V_right_V":-V,
           "rp_argument_m":0.55*mm, "R_m":0.68*0.55*mm, "lq_m":0.7*mm,
           "copper_zlen_m":35e-6, "cell_xysize_m":3*mm, "chop":True}
else:
    # Extract only the reviewed, unchanged wafer function; importing the
    # historical driver would create particles and advance them.
    source = ROOT / "reduced_models/mems_full_sim.py"
    node, = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name == "create_wafer"]
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"))
    V = 5000.0 / (2 if half else 1)
    wp.w3d.xmmin = wp.w3d.ymmin = -1.7*mm
    wp.w3d.xmmax = wp.w3d.ymmax = 1.7*mm
    wp.w3d.zmmin, wp.w3d.zmmax = -6*mm, 6*mm
    wp.w3d.nx = wp.w3d.ny = 150 if fine else 100
    wp.w3d.nz = 360 if fine else 240
    wp.w3d.l4symtry = True
    solver = wp.MRBlock3D()
    wp.registersolver(solver)
    # Preserve original local longitudinal refinement and wafer geometry.
    child = solver.addchild(mins=[wp.w3d.xmmin,wp.w3d.ymmin,-1.2*mm],
                           maxs=[0.01*mm,0.01*mm,1.2*mm],refinement=[1,1,3])
    left_V, right_V = (-V/2,V/2) if args.level == "differential" else (0.,V)
    wp.installconductor(create_wafer(-1.35*mm, voltage=left_V))
    wp.installconductor(create_wafer(1.35*mm, voltage=right_V))
    geo = {"type":"create_wafer pair", "center_m":0., "left_V":left_V, "right_V":right_V,
           "wafer_centers_m":[-1.35*mm,1.35*mm],"gap_width_m":2*mm,
           "wafer_length_m":0.7*mm,"cell_width_m":3*mm,"rin_m":0.55*mm,"rout_m":0.75*mm,
           "legacy_Vscale":1.0901,"refinement":[1,1,3],"child_z_extent_m":[-1.2*mm,1.2*mm]}

solve_start = time.monotonic()
wp.generate()
solve_seconds = time.monotonic() - solve_start
x, y, z, ix, iy = axis_indices()
dx, dy, dz = float(wp.w3d.dx), float(wp.w3d.dy), float(wp.w3d.dz)
phi = np.array(wp.getphi(ix=int(ix), iy=int(iy)), copy=True)
assert phi.shape == z.shape and np.isfinite(phi).all(), (phi.shape, z.shape, int(np.isfinite(phi).sum()), len(phi))
if args.element == "esq":
    ex = wp.getselfe(comp="x")
    ey = wp.getselfe(comp="y")
    assert ex.shape == ey.shape == (len(x),len(y),len(z))
    ex0, exp, exm = [np.array(ex[j,iy,:],copy=True) for j in (ix,ix+1,ix-1)]
    ey0, eyp, eym = [np.array(ey[ix,j,:],copy=True) for j in (iy,iy+1,iy-1)]
    # Retain both historical one-cell estimators; compare central difference.
    raw = dict(z_m=z, phi_V=phi, ex_axis_V_m=ex0, ex_plus_V_m=exp,
               ex_minus_V_m=exm,ey_axis_V_m=ey0,ey_plus_V_m=eyp,ey_minus_V_m=eym,
               gradient_legacy_V_m2=exp/dx,
               gradient_onecell_V_m2=(exp-ex0)/dx,
               gradient_centered_V_m2=(exp-exm)/(2*dx),
               ygradient_centered_V_m2=(eyp-eym)/(2*dy))
else:
    ez = np.array(wp.getselfe(comp="z",ix=int(ix),iy=int(iy)),copy=True)
    ex0 = np.array(wp.getselfe(comp="x",ix=int(ix),iy=int(iy)),copy=True)
    ey0 = np.array(wp.getselfe(comp="y",ix=int(ix),iy=int(iy)),copy=True)
    raw = dict(z_m=z, phi_V=phi, ez_V_m=ez, ex_axis_V_m=ex0, ey_axis_V_m=ey0)
    # Keep actual local refinement samples separately, not a resampling of the root.
    zc = np.linspace(-1.2*mm,1.2*mm,round(2.4*mm/(dz/3))+1)
    zero = np.zeros_like(zc)
    fields = np.zeros((6,len(zc)),dtype=float)
    solver.fetchfieldfrompositions(zero.copy(),zero.copy(),zc.copy(),*fields)
    p = np.zeros_like(zc)
    solver.fetchpotentialfrompositions(zero.copy(),zero.copy(),zc.copy(),p)
    raw.update(child_query_z_m=zc,child_query_ez_V_m=fields[2],child_query_phi_V=p)
for name, a in raw.items():
    assert np.isfinite(a).all(), name
np.savez(args.output/"raw_profiles.npz", **raw)
manifest = {"element":args.element,"level":args.level,"geometry":geo,"source_file":str(source.relative_to(ROOT)),
            "source_sha256":sha(source),"baseline":"403266998f1ae511f1aea7e241015fe66d40e8fd",
            "generator_sha256":sha(Path(__file__)),"reference_voltage_V":V,
            "mesh":{"nx":int(wp.w3d.nx),"ny":int(wp.w3d.ny),"nz":int(wp.w3d.nz),
                    "dx_m":dx,"dy_m":dy,"dz_m":dz,"x_extent_m":[float(x[0]),float(x[-1])],
                    "y_extent_m":[float(y[0]),float(y[-1])],"z_extent_m":[float(z[0]),float(z[-1])],
                    "l4symtry":bool(wp.w3d.l4symtry),"axis_indices":[int(ix),int(iy)]},
            "solver":{"type":"MRBlock3D","mgtol":float(wp.f3d.mgtol),"boundary_z":"Dirichlet zero",
                      "boundary_xy":"periodic","particle_steps":int(wp.top.it)},
            "environment":{"python":sys.version,"platform":platform.platform(),"warp":md.version("warp"),
                           "Forthon":md.version("Forthon"),"numpy":np.__version__,
                           "warp_binary_sha256":sha(Path(wp.__file__).parent/"warpC.cpython-311-darwin.so")},
            "solve_seconds":solve_seconds,"wall_seconds":time.monotonic()-start,
            "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "raw_sha256":sha(args.output/"raw_profiles.npz")}
assert manifest["solver"]["particle_steps"]==0
(args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2),flush=True)
