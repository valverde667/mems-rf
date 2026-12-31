"""Bounded, single-element static Warp solver. Does not edit legacy geometry."""
import argparse, hashlib, importlib.metadata as md, json, platform, resource, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("mode",choices=["infinite","literal","fixed"])
p.add_argument("ratio",type=float)
p.add_argument("output",type=Path)
p.add_argument("--dx-um",type=float,default=15)
p.add_argument("--dz-um",type=float,default=65)
p.add_argument("--half-z-mm",type=float,default=3.3476)
p.add_argument("--half-xy-mm",type=float,default=3.)
p.add_argument("--quadrature-check",action="store_true")
a=p.parse_args()
sys.argv=[sys.argv[0]]
from multipoles import ring, ratios, analytic_checks
import numpy as np
from scipy.integrate import simpson
import warp as wp
ROOT=Path(__file__).resolve().parents[2]
src=ROOT/"reduced_models/multipole_analysis/esq_geo.py"
sys.path.insert(0,str(src.parent))
from esq_geo import Mems_ESQ_SolidCyl
start=time.monotonic()
a.output.mkdir(parents=True,exist_ok=False)
mm=1e-3; um=1e-6; rp=.55*mm; R=a.ratio*rp; lq=1.264*rp; V=400.; cut=1.3*mm
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
wp.package("w3d")
inf=a.mode=="infinite"
halfxy=a.half_xy_mm*mm if inf else 1.5*mm
halfz=20*um if inf else a.half_z_mm*mm
wp.w3d.xmmin=wp.w3d.ymmin=-halfxy;wp.w3d.xmmax=wp.w3d.ymmax=halfxy
wp.w3d.nx=wp.w3d.ny=2*round(halfxy/(a.dx_um*um))
wp.w3d.zmmin=-halfz;wp.w3d.zmmax=halfz
wp.w3d.nz=4 if inf else 2*round(halfz/(a.dz_um*um))
wp.w3d.bound0=wp.periodic if inf else wp.dirichlet
wp.w3d.boundnz=wp.w3d.bound0
wp.w3d.boundxy=wp.dirichlet if inf else wp.periodic
wp.w3d.l4symtry=False;wp.f3d.mgtol=1e-8
wp.f3d.mgmaxiters=1500 if inf else 400
solver=wp.MRBlock3D();wp.registersolver(solver)
center=1.27*mm if a.mode=="literal" else rp+R
clear=center-R
assert clear>=rp-1e-12 and (inf or R<=.75*mm+1e-12)
assert np.sqrt(2)*center>2*R
if inf:
    assert center+R<halfxy-3*a.dx_um*um
    rods=[wp.ZCylinder(radius=R,length=4*halfz,xcent=cx,ycent=cy,voltage=v) for cx,cy,v in [(0,center,V),(0,-center,V),(-center,0,-V),(center,0,-V)]]
    conductor=sum(rods[1:],rods[0]);geom=dict(clear_radius_m=clear,center_m=center,rod_radius_m=R,outer_radius_m=center+R)
else:
    q=Mems_ESQ_SolidCyl(0.,V,-V,chop=True);q.set_geometry(rp=rp,R=R,lq=lq)
    frames=q.create_outer_box()
    if a.mode=="literal":
        rod=q.create_rods()
        pos_rods=rod.left.left;neg_rods=rod.left.right+rod.right
    else:
        # Explicit fixed plane clipping; unlike legacy translating the rod and
        # its CSG subtree, the clipping plane stays at the physical cell location.
        ch=wp.Box(xsize=10*mm,ysize=10*mm,zsize=10*mm)-wp.Box(xsize=2*cut,ysize=2*cut,zsize=10*mm)
        rodlist=[wp.ZCylinder(radius=R,length=lq+4*q.copper_zlen,xcent=cx,ycent=cy,voltage=v)-ch for cx,cy,v in [(0,center,V),(0,-center,V),(-center,0,-V),(center,0,-V)]]
        pos_rods=rodlist[0]+rodlist[1];neg_rods=rodlist[2]+rodlist[3]
        rod=pos_rods+neg_rods
    conductor=frames+rod
    # Actual CSG at rod center and both copper planes; test polarity occupancy
    # independent from analytical full-cylinder separation and frame clearance.
    grid=np.linspace(-1.5*mm,1.5*mm,301);xx,yy=np.meshgrid(grid,grid,indexing="xy")
    zplanes=np.array([-lq/2-q.copper_zlen,0,lq/2+q.copper_zlen])
    pos=frames.left+pos_rods; neg=frames.right+neg_rods
    masks=[]; overlaps=[]; rays=[];contacts=[];outers=[]
    ray=np.linspace(0,1.5*mm,15001)
    for k,z0 in enumerate(zplanes):
        zq=np.full(xx.size,z0)
        inside=lambda c: c.isinside(xx.ravel(),yy.ravel(),zq).isinside.reshape(xx.shape)!=0
        pm,nm=inside(pos),inside(neg)
        overlaps.append(int(np.count_nonzero(pm&nm)))
        masks.append(pm.astype(np.int8)-nm.astype(np.int8))
        for th in np.arange(4)*np.pi/2:
            sel=conductor.isinside(ray*np.cos(th),ray*np.sin(th),np.full_like(ray,z0)).isinside!=0
            i=np.flatnonzero(sel)[0];rays.append([z0,th,ray[i-1],ray[i]])
        if k!=1:
            intended=pos_rods if k==0 else neg_rods
            intended_frame=frames.left if k==0 else frames.right
            contact=inside(intended)&inside(intended_frame)
            contacts.append(int(contact.sum()))
        if k==1:
            outers=[float(np.max(np.abs(xx[pm|nm]))),float(np.max(np.abs(yy[pm|nm])))]
    assert not any(overlaps) and all(c>0 for c in contacts),(overlaps,contacts)
    assert all(lo-1e-12<=clear<=hi+1e-12 for _,_,lo,hi in rays),rays
    np.savez_compressed(a.output/"geometry.npz",grid_m=grid,z_planes_m=zplanes,polarity_masks=np.array(masks),axis_clearance_brackets_m=np.array(rays))
    geom=dict(clear_radius_m=clear,center_m=center,rod_radius_m=R,nominal_rp_m=rp,
              cell_width_m=.003,clip_half_width_m=cut,rod_length_m=lq+4*q.copper_zlen,copper_planes_m=zplanes[[0,-1]].tolist(),
              adjacent_full_cylinder_separation_m=np.sqrt(2)*center-2*R,
              rod_outer_extent_sampled_m=outers,frame_inner_halfwidth_m=.00145,
              overlap_sampled=overlaps,same_polarity_prong_contact_pixels=contacts,
              aperture_brackets_m=rays,geometry_sha256=sha(a.output/"geometry.npz"))
wp.installconductor(conductor)
ts=time.monotonic();wp.generate();solve_s=time.monotonic()-ts
print('SOLVER_ERROR',float(solver.mgerror),flush=True)
assert solver.mgerror<=1e-8, solver.mgerror
x,y,z=[np.asarray(v).copy() for v in (wp.w3d.xmesh,wp.w3d.ymesh,wp.w3d.zmesh)]
ix,iy=np.argmin(abs(x)),np.argmin(abs(y));dx=x[1]-x[0];dy=y[1]-y[0]
# Keep centered gradient, source one-cell gradient and longitudinally integrated
# transverse field. Simpson quadrature is applied before circular interpolation.
ex=wp.getselfe(comp="x");ey=wp.getselfe(comp="y")
assert ex.shape==ey.shape==(len(x),len(y),len(z))
assert np.isfinite(ex).all() and np.isfinite(ey).all()
g=(ex[ix+1,iy]-ex[ix-1,iy])/(2*dx)
gl=ex[ix+1,iy]/dx
leff=simpson(g,x=z)/g[np.argmax(abs(g))]
assert leff>0 and wp.top.it==0
exi=simpson(ex,x=z,axis=2)/leff;eyi=simpson(ey,x=z,axis=2)/leff
# Compute peak grid field over the full solved domain, not a breakdown prediction.
emag=wp.getselfe(comp="E"); assert np.isfinite(emag).all()
midx=np.unravel_index(np.argmax(emag),emag.shape);peak=float(emag[midx])
# Sample both near-bore and inner circles, hold rp normalization fixed even for literal geometry.
checks=[];rings={}
for rmm in [.385,.44,.495,.53]:
    for n in [256,1024,2048]:
        for order in [1,3]:
            b,theta,fx,fy=ring(x,y,exi,eyi,rmm*mm,rp,n,order)
            A,B=ratios(b)
            k=f"r{rmm:.3f}_n{n}_order{order}"
            checks.append(dict(key=k,r_m=rmm*mm,n=n,interpolation_order=order,An=b.real.tolist(),Bn=(-b.imag).tolist(),A_over_A2=A.tolist(),B_over_A2=B.tolist()))
            if n==1024:rings[k]=np.stack([theta,fx,fy])
quadrature=[]
if a.quadrature_check:
    ext=np.trapezoid(ex,x=z,axis=2)/leff;eyt=np.trapezoid(ey,x=z,axis=2)/leff
    for rmm in [.385,.44,.495,.53]:
        bt,*_=ring(x,y,ext,eyt,rmm*mm,rp,1024,1)
        At,Bt=ratios(bt);quadrature.append(dict(r_m=rmm*mm,A6_trapezoid=float(At[5]),A10_trapezoid=float(At[9])))
    rings.update(integrated_Ex_trapezoid_V_m=ext,integrated_Ey_trapezoid_V_m=eyt)
raw=a.output/"fields.npz"
np.savez_compressed(raw,x_m=x,y_m=y,z_m=z,integrated_Ex_V_m=exi,integrated_Ey_V_m=eyi,gradient_centered_V_m2=g,gradient_legacy_V_m2=gl,**rings)
manifest=dict(mode=a.mode,ratio=a.ratio,phase1b_baseline="0291f0b6f6a858061c618ea4082b5842a2433cb1",driver_sha256=sha(__file__),multipoles_sha256=sha(Path(__file__).with_name("multipoles.py")),legacy_geometry_sha256=sha(src),geometry=geom,
 mesh=dict(nx=len(x)-1,ny=len(y)-1,nz=len(z)-1,dx_m=float(dx),dy_m=float(dy),dz_m=float(z[1]-z[0]),x_extent_m=[float(x[0]),float(x[-1])],z_extent_m=[float(z[0]),float(z[-1])],boundary_xy="Dirichlet" if inf else "periodic",boundary_z="periodic" if inf else "Dirichlet",mgtol=1e-8),
 environment=dict(python=sys.version,platform=platform.platform(),warp=md.version("warp"),numpy=np.__version__,scipy=md.version("scipy"),warp_binary_sha256=sha(Path(wp.__file__).parent/"warpC.cpython-311-darwin.so")),
 solver_error=float(solver.mgerror),peak_grid_field_V_m=peak,peak_grid_field_xyz_m=[float(v[i]) for v,i in zip((x,y,z),midx)],peak_gradient_V_m2=float(g[np.argmax(abs(g))]),center_gradient_V_m2=float(g[len(g)//2]),effective_length_m=float(leff),pole_bias_V=V,
 axial_gradient_relative_variation=float(np.ptp(g)/np.max(abs(g))),solver_s=solve_s,wall_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,particle_steps=int(wp.top.it),fields_sha256=sha(raw),spectra=checks,quadrature_check=quadrature)
(a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("RESULT",a.mode,a.ratio,float(leff),next(c["A_over_A2"][5] for c in checks if c["key"]=="r0.530_n1024_order1"),solve_s,flush=True)
