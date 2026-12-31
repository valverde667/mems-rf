"""Phase I-B bounded static Warp reproduction; no PIC imports or steps."""
import argparse, ast, hashlib, importlib.metadata as md, json, platform, resource, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser()
p.add_argument("case",choices=["esq_single","esq_four","rf_two","rf_two_fine"])
p.add_argument("output",type=Path)
p.add_argument("--native",action="store_true",help="Archive actual child mesh nodes as well as interpolated query traces")
a=p.parse_args()
sys.argv=[sys.argv[0]]
import numpy as np
import scipy.constants as SC
import warp as wp
mm=1e-3; um=1e-6
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
start=time.monotonic()
a.output.mkdir(parents=True,exist_ok=False)
wp.package("w3d")
wp.w3d.bound0=wp.dirichlet;wp.w3d.boundnz=wp.dirichlet;wp.w3d.boundxy=wp.periodic
def get_geometry(q):
    # Independent analytic radius/clearance and a query of Warp's CSG at the
    # rod and both copper planes. The CSG assembly uses its child coordinates.
    rods=q.generate()
    ray=np.linspace(0,1.5*mm,15001)
    zplanes=np.array([q.zc-q.lq/2-q.copper_zlen,q.zc,q.zc+q.lq/2+q.copper_zlen])
    rays=[]
    for z in zplanes:
        for angle in np.arange(0,360,90)*np.pi/180:
            inside=rods.isinside(ray*np.cos(angle),ray*np.sin(angle),np.full_like(ray,z)).isinside!=0
            ix=np.flatnonzero(inside)
            assert len(ix)>0 and ix[0]>0
            rays.append([float(z-q.zc),float(angle),float(ray[ix[0]-1]),float(ray[ix[0]])])
    grid=np.linspace(-1.5*mm,1.5*mm,601)
    xx,yy=np.meshgrid(grid,grid,indexing="xy"); masks=[]
    # No opposite-polarity overlap: use actual assembly subtrees, not hypothetical
    # full rods. Geometry source generates square_conds+rods with binary additions.
    pos_rods=rods.right.left.left
    neg_left=rods.right.left.right
    neg_right=rods.right.right
    pos=rods.left.left+pos_rods
    neg=rods.left.right+neg_left+neg_right
    overlap=[]
    for z in zplanes:
        zp=np.full(xx.size,z)
        posmask=pos.isinside(xx.ravel(),yy.ravel(),zp).isinside.reshape(xx.shape)!=0
        negmask=neg.isinside(xx.ravel(),yy.ravel(),zp).isinside.reshape(xx.shape)!=0
        masks.append(np.where(posmask,1,0)-np.where(negmask,1,0))
        overlap.append(int(np.count_nonzero(posmask&negmask)))
    assert not any(overlap),overlap
    # For this constructor, all rods' underlying centers are fixed at 1.27 mm,
    # and the 2.6 mm chopping box preserves the interior arc. Check the measured
    # clear radius brackets the analytic nearest surface.
    clearance=1.27*mm-q.R
    assert all(low-1e-12<=clearance<=hi+1e-12 for _,_,low,hi in rays),rays
    assert clearance>=q.rp
    return dict(grid_m=grid,z_planes_m=zplanes-q.zc,polarity_mask=np.asarray(masks),axis_clearance_brackets=np.asarray(rays)),dict(
        nominal_aperture_m=q.rp,rod_radius_m=q.R,rod_center_radial_m=1.27*mm,clear_aperture_radius_m=clearance,
        adjacent_full_cylinder_surface_separation_m=np.sqrt(2)*1.27*mm-2*q.R,
        rod_length_m=q.lq+4*q.copper_zlen,nominal_lq_m=q.lq,copper_thickness_m=q.copper_zlen,
        cell_outer_m=q.cell_xysize,cell_inner_m=q.cell_xysize-.1*mm,prong_dims_m=[q.prong_short_dim,q.prong_long_dim],
        chop_box_inner_m=2.6*mm,positive_negative_overlap_sampled=overlap,ray_spacing_m=1e-7,xy_query_spacing_m=5e-6)
if a.case.startswith("esq"):
    source=ROOT/"reduced_models/multipole_analysis/esq_geo.py"
    driver=ROOT/"reduced_models/multipole_analysis/esq_field_analysis.py"
    sys.path.insert(0,str(source.parent))
    from esq_geo import Mems_ESQ_SolidCyl
    rp=.55*mm; R=1.304*rp; lq=1.264*rp; V=400.; d=3*mm
    fn,=[n for n in ast.parse(driver.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="calc_zmatch_sect"]
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(driver),"exec"))
    centers=calc_zmatch_sect(lq,d,Nq=4) if a.case=="esq_four" else np.array([0.])
    wp.w3d.xmmin=wp.w3d.ymmin=-1.5*mm;wp.w3d.xmmax=wp.w3d.ymmax=1.5*mm
    wp.w3d.nx=wp.w3d.ny=int(3*mm/(10*um))
    wp.w3d.zmmin=float(centers[0]-lq/2-d);wp.w3d.zmmax=float(centers[-1]+lq/2+d)
    wp.w3d.nz=int((wp.w3d.zmmax-wp.w3d.zmmin)/(65*um))
    wp.w3d.l4symtry=False;wp.f3d.mgtol=1e-8
    solver=wp.MRBlock3D();wp.registersolver(solver)
    q=Mems_ESQ_SolidCyl(float(centers[0]),V,-V,chop=True)
    q.set_geometry(rp=rp,R=R,lq=lq)
    raw_geometry,geom=get_geometry(q)
    np.savez(a.output/"geometry.npz",**raw_geometry)
    for i,z in enumerate(centers):
        v=V*(-1)**i
        quad=Mems_ESQ_SolidCyl(float(z),v,-v,chop=True)
        quad.set_geometry(rp=rp,R=R,lq=lq)
        wp.installconductor(quad.generate())
    geom.update(centers_m=centers.tolist(),biases_V=[[V*(-1)**i,-V*(-1)**i] for i in range(len(centers))],
                rp_argument_m=rp,rod_fraction_arg=1.0,rod_fraction_used_by_constructor=False,
                cut_half_width_m=1.3*mm,aperture_ideal_estimate_m2_inverse=2/rp**2)
else:
    source=ROOT/"reduced_models/gap_field_function.py";driver=source
    tree=ast.parse(source.read_text())
    node,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="create_wafer"]
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"))
    # Static positioning expressions transcribed from the original driver.
    Vscale=1.0901; Vg=5e3*Vscale; V=Vg/Vscale; f=13.06e6
    mass=39.948*SC.physical_constants["atomic mass constant energy equivalent in MeV"][0]*1e6
    E_s=7e3; phi_s=np.array([-np.pi/2,-np.pi/3]); gap_dist=[]
    for i in range(2):
        beta=np.sqrt(2*E_s/mass)
        this_cent=beta*SC.c/2/f
        off=(phi_s[i]-phi_s[i-1])*beta*SC.c/f/(2*np.pi)
        gap_dist.append((phi_s[i]+np.pi)*beta*SC.c/(2*np.pi)/f if i==0 else this_cent+off)
        E_s+=V*np.cos(phi_s[i])
    centers=np.cumsum(gap_dist)
    wp.w3d.xmmin=wp.w3d.ymmin=-1.7*mm;wp.w3d.xmmax=wp.w3d.ymmax=1.7*mm
    fine=a.case=="rf_two_fine"
    wp.w3d.nx=wp.w3d.ny=150 if fine else 100
    wp.w3d.zmmin=-16*mm;wp.w3d.zmmax=float(centers[-1]+10*mm)
    wp.w3d.nz=round((wp.w3d.zmmax-wp.w3d.zmmin)/(50*um))*(2 if fine else 1)
    wp.w3d.l4symtry=True;wp.f3d.mgtol=1e-6
    solver=wp.MRBlock3D();wp.registersolver(solver)
    children=[]
    for z in centers:
        children.append(solver.addchild(mins=[wp.w3d.xmmin,wp.w3d.ymmin,float(z-1.2*mm)],maxs=[.01*mm,.01*mm,float(z+1.2*mm)],refinement=[1,1,3]))
    wafer_centers=[]
    for i,z in enumerate(centers):
        for offset,bias in [(-1.35*mm,0. if i==0 else V),(1.35*mm,V if i==0 else 0.)]:
            c=float(z+offset)
            wp.installconductor(create_wafer(c,voltage=bias));wafer_centers.append([c,bias])
    geom=dict(centers_m=centers.tolist(),wafer_centers_bias=wafer_centers,wafer_length_m=.7*mm,gap_width_m=2*mm,
              cell_width_m=3*mm,rin_m=.55*mm,rout_m=.75*mm,frequency_Hz=f,initial_energy_eV=7000.,reference_mass_eV=mass,
              synchronous_phases_rad=phi_s.tolist(),legacy_Vscale=Vscale,Vgset_V=V,nominal_ideal_dc_V_m=V/(2*mm),refinement=[1,1,3],
              child_requested_z_extent_m=[[float(c-1.2*mm),float(c+1.2*mm)] for c in centers],
              diagnostic_scraper_installed_as_conductor=False)
ts=time.monotonic()
wp.generate()
solve_seconds=time.monotonic()-ts
x,y,z=[np.array(v,copy=True) for v in (wp.w3d.xmesh,wp.w3d.ymesh,wp.w3d.zmesh)]
ix,iy=int(np.argmin(abs(x))),int(np.argmin(abs(y)))
assert abs(x[ix])<1e-12 and abs(y[iy])<1e-12
dx,dy,dz=float(wp.w3d.dx),float(wp.w3d.dy),float(wp.w3d.dz)
phi=np.array(wp.getphi(ix=ix,iy=iy),copy=True)
assert phi.shape==z.shape and np.isfinite(phi).all()
raw=dict(z_m=z,phi_V=phi)
if a.case.startswith("esq"):
    # No full-field copies: query individual transverse lines.
    ex=[np.array(wp.getselfe(comp="x",ix=j,iy=iy),copy=True) for j in (ix-1,ix,ix+1)]
    ey=[np.array(wp.getselfe(comp="y",ix=ix,iy=j),copy=True) for j in (iy-1,iy,iy+1)]
    raw.update(ex_minus_V_m=ex[0],ex_axis_V_m=ex[1],ex_plus_V_m=ex[2],ey_minus_V_m=ey[0],ey_axis_V_m=ey[1],ey_plus_V_m=ey[2],
               gradient_legacy_V_m2=ex[2]/dx,gradient_onecell_V_m2=(ex[2]-ex[1])/dx,gradient_centered_V_m2=(ex[2]-ex[0])/(2*dx),
               ygradient_centered_V_m2=(ey[2]-ey[0])/(2*dy))
else:
    for comp in "xyz":raw[f"e{comp}_axis_V_m"]=np.array(wp.getselfe(comp=comp,ix=ix,iy=iy),copy=True)
    # Separate child-resolved query tracks at approximately the native dz/3 spacing.
    # These points are chosen within the requested child region at dz/3; store
    # query positions and results, never assert global uniform refinement.
    for i,c in enumerate(centers):
        zz=np.linspace(c-1.2*mm,c+1.2*mm,round(2.4*mm/(dz/3))+1)
        zero=np.zeros_like(zz);fields=np.zeros((6,len(zz)));pot=np.zeros_like(zz)
        solver.fetchfieldfrompositions(zero.copy(),zero.copy(),zz.copy(),*fields)
        solver.fetchpotentialfrompositions(zero.copy(),zero.copy(),zz.copy(),pot)
        raw.update({f"child{i}_query_z_m":zz,f"child{i}_query_ez_V_m":fields[2],f"child{i}_query_phi_V":pot})
    if a.native:
        geom["native_children"]=[]
        for i,child in enumerate(children):
            xx,yy,zz=[np.asarray(t, dtype=float).copy() for t in (child.xmeshlocal, child.ymeshlocal, child.zmeshlocal)]
            jx,jy=int(np.argmin(abs(xx))),int(np.argmin(abs(yy)))
            assert abs(xx[jx])<1e-12 and abs(yy[jy])<1e-12
            en=np.array(wp.getselfe(comp="z",ix=jx,iy=jy,solver=child),copy=True)
            pn=np.array(wp.getphi(ix=jx,iy=jy,solver=child),copy=True)
            assert en.shape==pn.shape==zz.shape,(en.shape,pn.shape,zz.shape)
            raw.update({f"child{i}_native_z_m":zz,f"child{i}_native_ez_V_m":en,f"child{i}_native_phi_V":pn})
            geom["native_children"].append(dict(dz_m=float(child.dz),z_extent_m=[float(zz[0]),float(zz[-1])],count=len(zz),
                requested_z_extent_m=[float(centers[i]-1.2*mm),float(centers[i]+1.2*mm)],axis_indices=[jx,jy]))
for k,v in raw.items():assert np.isfinite(v).all(),k
assert len(z)==len(phi) and np.all(np.diff(z)>0) and int(wp.top.it)==0
np.savez(a.output/"raw_profiles.npz",**raw)
manifest=dict(case=a.case,phase1a_baseline="80bc0ed5f8f08fae502d7245f3fc78bde375d8fd",historical_baseline="403266998f1ae511f1aea7e241015fe66d40e8fd",
              source_file=str(source.relative_to(ROOT)),source_sha256=sha(source),driver_file=str(driver.relative_to(ROOT)),driver_sha256=sha(driver),
              generator_sha256=sha(Path(__file__)),geometry=geom,reference_voltage_V=V,
              mesh=dict(nx=int(wp.w3d.nx),ny=int(wp.w3d.ny),nz=int(wp.w3d.nz),dx_m=dx,dy_m=dy,dz_m=dz,
                        x_extent_m=[float(x[0]),float(x[-1])],y_extent_m=[float(y[0]),float(y[-1])],z_extent_m=[float(z[0]),float(z[-1])],axis_indices=[ix,iy],l4symtry=bool(wp.w3d.l4symtry)),
              solver=dict(type="MRBlock3D",mgtol=float(wp.f3d.mgtol),boundary_z="Dirichlet zero",boundary_xy="periodic",particle_steps=int(wp.top.it)),
              environment=dict(python=sys.version,platform=platform.platform(),warp=md.version("warp"),Forthon=md.version("Forthon"),numpy=np.__version__,
                               warp_binary_sha256=sha(Path(wp.__file__).parent/"warpC.cpython-311-darwin.so")),
              solve_seconds=solve_seconds,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              raw_sha256=sha(a.output/"raw_profiles.npz"))
if a.case.startswith("esq"):manifest["geometry_sha256"]=sha(a.output/"geometry.npz")
(a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2),flush=True)

