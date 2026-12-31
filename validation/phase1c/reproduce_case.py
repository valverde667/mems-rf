"""Replay a single archived static case from its recorded configuration.
Run from the branch root with the validated Warp environment activated.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("output",type=Path)
a=p.parse_args();m=json.loads(a.manifest.read_text());out=a.output.resolve()
if out.exists():raise FileExistsError(out)
if m["mode"]=="infinite_2d":
    cmd=[sys.executable,str(here/"solve_infinite_2d.py"),str(m["ratio"]),str(out),"--dx-um",str(m["dx_m"]*1e6),"--half-mm",str(m["half_extent_m"]*1e3)]
elif m["mode"] in ("literal","fixed"):
    mesh=m["mesh"];cmd=[sys.executable,str(here/"solve_esq.py"),m["mode"],str(m["ratio"]),str(out),"--dx-um",str(mesh["dx_m"]*1e6),"--dz-um",str(mesh["dz_m"]*1e6),"--half-z-mm",str(mesh["z_extent_m"][-1]*1e3)]
    if m.get("quadrature_check"):cmd.append("--quadrature-check")
else:raise ValueError("Only accepted planar or isolated finite cases are supported")
print("Replay:",cmd,flush=True)
subprocess.run(cmd,check=True,env={**os.environ,"MPLBACKEND":"Agg"})
