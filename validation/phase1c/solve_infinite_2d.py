"""Longitudinally invariant Laplace benchmark: XZ plane represents physical XY."""
import argparse,hashlib,json,sys,time,resource
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("ratio",type=float);p.add_argument("output",type=Path)
p.add_argument("--dx-um",type=float,default=5);p.add_argument("--half-mm",type=float,default=3)
a=p.parse_args();sys.argv=[sys.argv[0]]
import numpy as np
import warp as wp
from multipoles import ring,ratios
start=time.monotonic();a.output.mkdir(parents=True,exist_ok=False)
rp=.55e-3;R=rp*a.ratio;c=rp+R;V=400.
half=a.half_mm*1e-3;assert c+R<half
wp.package("w3d")
wp.w3d.solvergeom=wp.w3d.XZgeom
wp.w3d.xmmin=wp.w3d.zmmin=-half;wp.w3d.xmmax=wp.w3d.zmmax=half
wp.w3d.ymmin=-1e-5;wp.w3d.ymmax=1e-5;wp.w3d.ny=0
wp.w3d.nx=wp.w3d.nz=2*round(half/(a.dx_um*1e-6))
wp.w3d.bound0=wp.w3d.boundnz=wp.w3d.boundxy=wp.dirichlet
wp.f3d.mgtol=1e-8;wp.f3d.mgmaxiters=500
solver=wp.MultiGrid2D();wp.registersolver(solver)
for x,z,v in [(0,c,V),(0,-c,V),(-c,0,-V),(c,0,-V)]:
    wp.installconductor(wp.YCylinder(radius=R,length=.01,xcent=x,zcent=z,voltage=v))
ts=time.monotonic();wp.generate();solve=time.monotonic()-ts
print("SOLVER_ERROR",solver.mgerror,flush=True)
assert solver.mgerror<=1e-8 and wp.top.it==0
x=np.asarray(wp.w3d.xmesh).copy();y=np.asarray(wp.w3d.zmesh).copy()
ex=np.squeeze(wp.getselfe(comp="x"));ey=np.squeeze(wp.getselfe(comp="z"))
assert ex.shape==ey.shape==(len(x),len(y)) and np.isfinite(ex).all() and np.isfinite(ey).all()
spec=[]
for rmm in [.385,.44,.495,.53,.54]:
    for order in [1,3]:
        for n in [256,1024,2048]:
            b,*_=ring(x,y,ex,ey,rmm*1e-3,rp,n,order)
            A,B=ratios(b)
            spec.append(dict(r_m=rmm*1e-3,order=order,n=n,An=b.real.tolist(),Bn=(-b.imag).tolist(),A_over_A2=A.tolist(),B_over_A2=B.tolist()))
np.savez_compressed(a.output/"fields.npz",x_m=x,y_m=y,Ex_V_m=ex,Ey_V_m=ey)
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
res=dict(mode="infinite_2d",ratio=a.ratio,dx_m=float(x[1]-x[0]),half_extent_m=half,clear_radius_m=rp,rod_center_m=c,rod_radius_m=R,bias_V=V,solver_error=float(solver.mgerror),solver_s=solve,wall_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,particle_steps=int(wp.top.it),driver_sha256=sha(__file__),multipoles_sha256=sha(Path(__file__).with_name("multipoles.py")),fields_sha256=sha(a.output/"fields.npz"),spectra=spec)
(a.output/"manifest.json").write_text(json.dumps(res,indent=2)+"\n")
print("RESULT",a.ratio,next(s["A_over_A2"][5] for s in spec if np.isclose(s["r_m"],.53e-3) and s["n"]==1024 and s["order"]==1),solve,flush=True)
