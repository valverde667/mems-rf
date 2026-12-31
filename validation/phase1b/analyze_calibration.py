"""Audit the bounded static Phase I-B profiles. No solver or particle imports."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import simpson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def area(z,f):return float(np.trapezoid(f,z))
def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def zeros(z,f):
    ids=np.flatnonzero(f[:-1]*f[1:]<0)
    return [float(z[i]-f[i]*(z[i+1]-z[i])/(f[i+1]-f[i])) for i in ids]
def threshold_support(z,f,cut=1e-3):
    peak=float(abs(f).max());sel=np.flatnonzero(abs(f)>=cut*peak);i,j=int(sel[0]),int(sel[-1])
    lo,hi=float(z[i]),float(z[j]);support=abs(f[i:j+1]);out=dict(
        threshold_fraction=cut,window_m=[lo,hi],sample_indices=[i,j],samples=j-i+1,
        endpoint_signed_fraction=(f[[i,j]]/peak).tolist(),endpoint_jump_abs_fraction=(abs(f[[i,j]])/peak).tolist(),
        native_sample_interval_m=[float(z[i+1]-z[i]),float(z[j]-z[j-1])],
        edge_jump_over_native_step_per_m=[float(abs(f[i])/peak/(z[i+1]-z[i])),float(abs(f[j])/peak/(z[j]-z[j-1]))],
        signed_area=area(z[i:j+1],f[i:j+1]),absolute_area=area(z[i:j+1],support),
        simpson_abs_area=float(simpson(support,x=z[i:j+1])),excluded_absolute_area=area(z,abs(f))-area(z[i:j+1],support),
        threshold_interpolated_m=[None,None],zero_crossings_m=zeros(z,f))
    # Interpolate crossings only; preserve original discrete samples. No new
    # production map or smoothing. Use linear interpolation of signed fields.
    t=cut*peak
    if i>0:
        f0,f1=abs(f[i-1]),abs(f[i])
        x=z[i-1]+(t-f0)*(z[i]-z[i-1])/(f1-f0)
        out["threshold_interpolated_m"][0]=float(x)
    if j<len(z)-1:
        f0,f1=abs(f[j]),abs(f[j+1])
        x=z[j]+(t-f0)*(z[j+1]-z[j])/(f1-f0)
        out["threshold_interpolated_m"][1]=float(x)
    out["interpolated_threshold_extension_abs_area"]=sum(
        (abs(f[k])+t)/2*abs(x-z[k]) for k,x in zip((i,j),out["threshold_interpolated_m"]) if x is not None)
    return out
def loadcase(src,key,out):
    d=src/key;m=json.loads((d/"manifest.json").read_text());raw=d/"raw_profiles.npz"
    assert sha(raw)==m["raw_sha256"] and m["solver"]["particle_steps"]==0
    with np.load(raw,allow_pickle=False) as z: a={k:z[k] for k in z.files}
    assert all(np.isfinite(v).all() for v in a.values()) and np.all(np.diff(a["z_m"])>0)
    for name in ("manifest.json","raw_profiles.npz","geometry.npz"):
        if (d/name).exists():
            if name=="geometry.npz":assert sha(d/name)==m["geometry_sha256"]
            shutil.copy2(d/name,out/f"{key}_{name}")
    return a,m
def esq(a,m):
    z=a["z_m"]; g=a["gradient_legacy_V_m2"];c=a["gradient_centered_V_m2"]
    centers=np.asarray(m["geometry"]["centers_m"]);V=m["reference_voltage_V"];bounds=np.r_[z[0],(centers[1:]+centers[:-1])/2,z[-1]]
    rows=[]
    for i,zc in enumerate(centers):
        ids=(z>=bounds[i])&(z<=bounds[i+1]);zz=z[ids]-zc;gg=g[ids]*(-1)**i
        peak=float(gg.max());ar=area(zz,gg)
        s=threshold_support(zz,gg)
        s.update(center_m=float(zc),polarity_sign=(-1)**i,peak_V_m2=peak,peak_per_bias_V_m2_per_V=peak/V,
                 peak_per_pole_difference_V_m2_per_V=peak/(2*V),signed_full_area_V_m=ar,full_abs_area_V_m=area(zz,abs(gg)),
                 effective_length_m=ar/peak,absolute_effective_length_m=area(zz,abs(gg))/peak,
                 legacy_multiplier_ratio=6.40e6/(peak/V),full_window_m=[float(zz[0]),float(zz[-1])],
                 full_endpoint_signed_fraction=(gg[[0,-1]]/peak).tolist())
        rows.append(s)
    return dict(lobes=rows,legacy_centered_rel_l2=rel(g,c),onecell_centered_rel_l2=rel(a["gradient_onecell_V_m2"],c),
                rotated_reflected_rel_l2=rel(c,-a["ygradient_centered_V_m2"][::-1]) if len(centers)==1 else None,
                raw_zero_crossings_m=zeros(z,g),max_axis_transverse_V_m=float(max(abs(a["ex_axis_V_m"]).max(),abs(a["ey_axis_V_m"]).max())))
def rf(a,m):
    z=a["z_m"];e=a["ez_axis_V_m"];p=a["phi_V"];V=m["reference_voltage_V"];c=np.array(m["geometry"]["centers_m"])
    midpoint=int(np.where(z<=sum(c)/2)[0][-1])
    # Exact source slice excludes midpoint index, then first/last above 0.001 peak.
    # Source takes abs; keep signed counterpart before rectification.
    s=threshold_support(z[:midpoint]-c[0],e[:midpoint]);i,j=s["sample_indices"]
    zz=z[i:j+1]-c[0];ee=e[i:j+1];peak=float(abs(ee).max());ar=area(zz,ee);ab=area(zz,abs(ee))
    rise=float(p[i]-p[j])
    s.update(peak_V_m=peak,peak_per_bias_m_inverse=peak/V,integral_normalization_m_inverse=peak/ab,legacy_integral_per_requested_V=657.3317*ab/peak,
             signed_integral_V=ar,absolute_integral_V=ab,potential_drop_V=rise,integral_potential_rel_error=abs(ar-rise)/abs(rise),
             effective_length_m=ab/peak,simpson_effective_length_m=s["simpson_abs_area"]/peak,
             midpoint_index=midpoint,midpoint_position_m=float(z[midpoint]-c[0]),midpoint_signed_fraction=float(e[midpoint]/peak),
             signed_fraction_of_applied_voltage=ar/V,absolute_fraction_of_applied_voltage=ab/V,
             field_jump_V_m=(abs(ee[[0,-1]])).tolist())
    children=[]
    for i in range(2):
        zz2=a[f"child{i}_query_z_m"];es=a[f"child{i}_query_ez_V_m"];pp=a[f"child{i}_query_phi_V"]
        r=dict(query_count=len(zz2),query_spacing_m=float(zz2[1]-zz2[0]),query_vs_root_interp_rel_l2=rel(np.interp(zz2,z,e),es),
               query_integral_V=area(zz2,es),query_potential_drop_V=float(pp[0]-pp[-1]))
        if f"child{i}_native_z_m" in a:
            nz=a[f"child{i}_native_z_m"];ne=a[f"child{i}_native_ez_V_m"];npot=a[f"child{i}_native_phi_V"]
            r.update(native_count=len(nz),native_spacing_m=float(nz[1]-nz[0]),native_extent_m=[float(nz[0]),float(nz[-1])],
                     native_integral_V=area(nz,ne),native_potential_drop_V=float(npot[0]-npot[-1]),native_vs_root_interp_rel_l2=rel(np.interp(nz,z,e),ne),
                     native_peak_V_m=float(abs(ne).max()))
            if i==0:
                k,l=s["sample_indices"]
                # Diagnostic integration only: replace interior root nodes with
                # child-native samples within the requested refined region.
                lo,hi=m["geometry"]["child_requested_z_extent_m"][0]
                native=(nz>=lo)&(nz<=hi)
                root=(z[k:l+1]<nz[native][0])|(z[k:l+1]>nz[native][-1])
                hz=np.r_[z[k:l+1][root],nz[native]];hf=np.r_[e[k:l+1][root],ne[native]]
                order=np.argsort(hz);hz=hz[order];hf=hf[order];assert np.all(np.diff(hz)>0)
                r.update(hybrid_diagnostic_integral_V=area(hz,hf),hybrid_peak_V_m=float(abs(hf).max()),
                         hybrid_integral_relative_change=area(hz,hf)/ar-1)
        children.append(r)
    return dict(crop=s,global_signed_integral_V=area(z,e),global_potential_drop_V=float(p[0]-p[-1]),
                global_zero_crossings_m=zeros(z,e),max_axis_transverse_V_m=float(max(abs(a["ex_axis_V_m"]).max(),abs(a["ey_axis_V_m"]).max())),
                children=children)

def main():
    p=argparse.ArgumentParser();p.add_argument("solver_dir",type=Path);p.add_argument("results_dir",type=Path);p.add_argument("--phase1a",type=Path,default=Path(__file__).resolve().parents[1]/"phase1a/results")
    args=p.parse_args();o=args.results_dir;o.mkdir(parents=True,exist_ok=False)
    cases={k:loadcase(args.solver_dir,k,o) for k in ["esq_single","esq_four","rf_two","rf_two_fine","rf_two_native"]}
    stats={k:(esq(a,m) if k.startswith("esq") else rf(a,m)) for k,(a,m) in cases.items()}
    base,mb=cases["rf_two"];fine,mf=cases["rf_two_fine"];native,mn=cases["rf_two_native"]
    assert all(np.array_equal(base[k],native[k]) for k in base)
    ca=stats["rf_two"]["crop"];cf=stats["rf_two_fine"]["crop"]
    aa=json.loads((args.phase1a/"summary.json").read_text())
    comp=dict(rf_mesh_root_rel_l2=rel(np.interp(base["z_m"],fine["z_m"],fine["ez_axis_V_m"]),base["ez_axis_V_m"]),
              rf_peak_relative_change=cf["peak_V_m"]/ca["peak_V_m"]-1,
              rf_signed_area_relative_change=cf["signed_integral_V"]/ca["signed_integral_V"]-1,
              rf_effective_length_relative_change=cf["effective_length_m"]/ca["effective_length_m"]-1,
              esq_phase1a=aa["cases"]["esq_base"],rf_phase1a_differential=aa["cases"]["rf_base"]["differential_lobe"],
              esq_four_peak_coefficient_range=[min(l["peak_per_bias_V_m2_per_V"] for l in stats["esq_four"]["lobes"]),max(l["peak_per_bias_V_m2_per_V"] for l in stats["esq_four"]["lobes"])],
              rf_native_exact_root_replay=True)
    ea,em=cases["esq_single"];ga=ea["gradient_legacy_V_m2"]
    first,last=ca["sample_indices"];z=base["z_m"][first:last+1]-mb["geometry"]["centers_m"][0];e=base["ez_axis_V_m"][first:last+1]
    for name,data in {"optimized_esq_z.npy":ea["z_m"],"optimized_esq_gradient_signed_peak.npy":ga/abs(ga).max(),
                      "historical_rf_first_gap_z.npy":z,"historical_rf_first_gap_signed_peak.npy":e/abs(e).max(),
                      "historical_rf_first_gap_abs_peak.npy":abs(e)/abs(e).max()}.items():np.save(o/name,data)
    logs={}
    for f in sorted((args.solver_dir/"attempts").glob("*.log")):
        logs[f.name]=sha(f);(o/f.name).write_text("\n".join(l.rstrip() for l in f.read_text(errors="replace").replace(str(Path.home()),"<HOME>").splitlines())+"\n")
    checks=dict(esq_clearance_confirmed=all(m["geometry"]["clear_aperture_radius_m"]>=m["geometry"]["nominal_aperture_m"] and not any(m["geometry"]["positive_negative_overlap_sampled"]) for a,m in [cases["esq_single"],cases["esq_four"]]),
                esq_centered_gradient_agreement=all(stats[k]["legacy_centered_rel_l2"]<.001 for k in ("esq_single","esq_four")),
                esq_isolated_rotated_symmetry=stats["esq_single"]["rotated_reflected_rel_l2"]<.002,
                rf_crop_integral_potential_agreement=all(stats[k]["crop"]["integral_potential_rel_error"]<.001 for k in ("rf_two","rf_two_fine","rf_two_native")),
                rf_mesh_peak_and_area_lt_1pct=max(abs(comp["rf_peak_relative_change"]),abs(comp["rf_signed_area_relative_change"]))<.01,
                rf_native_integral_identity=all(abs(c["native_integral_V"]-c["native_potential_drop_V"])<1e-6 for c in stats["rf_two_native"]["children"]),
                rf_native_exact_root_replay=comp["rf_native_exact_root_replay"])
    # No numerical acceptance criterion is agreement with a historical scale factor.
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axs=plt.subplots(1,3,figsize=(9,3),layout="constrained")
    with np.load(args.solver_dir/"esq_single/geometry.npz") as geom:
        for j,ax in enumerate(axs):
            q=geom["grid_m"]*1e3;mask=geom["polarity_mask"][j]
            ax.pcolormesh(q,q,mask,cmap=ListedColormap(["#3465A4","#ffffff","#d55e00"]),vmin=-1,vmax=1,shading="auto")
            ax.add_patch(plt.Circle((0,0),em["geometry"]["nominal_aperture_m"]*1e3,fill=False,color="black",lw=.8,ls="--"))
            ax.set(aspect="equal",xlabel="x (mm)",ylabel="y (mm)",title=f"z = {geom['z_planes_m'][j]*1e3:.4f} mm")
    fig.savefig(o/"esq_actual_conductors.pdf");plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(8.5,6),layout="constrained")
    with np.load(args.phase1a/"esq_base_raw_profiles.npz") as old:
        axs[0,0].plot(old["z_m"]*1e3,old["gradient_onecell_V_m2"]/100/1e6,label="I-A representative")
    axs[0,0].plot(ea["z_m"]*1e3,ga/400/1e6,label="I-B optimized")
    axs[0,0].axhline(6.4,ls="--",lw=.8,c=".3",label="Legacy peak coefficient")
    axs[0,0].set(ylabel="Gradient per bias (10⁶ m⁻²)",xlabel="Local z (mm)")
    ax=axs[0,1];f4,m4=cases["esq_four"];ax.plot(f4["z_m"]*1e3,f4["gradient_legacy_V_m2"]/400/1e6,c="#3465A4")
    for cc in m4["geometry"]["centers_m"]:ax.axvline(cc*1e3,c=".65",lw=.7,ls=":")
    ax.set(xlabel="z (mm)",ylabel="Signed gradient per bias (10⁶ m⁻²)")
    ax=axs[1,0]
    for a,m,l in [(base,mb,"Base"),(fine,mf,"Finer")]:ax.plot(a["z_m"]*1e3,a["ez_axis_V_m"]/1e6,label=l,lw=1)
    ax.set(xlabel="z (mm)",ylabel="Signed axial field (MV/m)")
    ax=axs[1,1]
    for a,m,l in [(base,mb,"Base"),(fine,mf,"Finer")]:ax.plot(a["z_m"]*1e3,a["phi_V"]/1e3,label=l,lw=1)
    ax.set(xlabel="z (mm)",ylabel="On-axis potential (kV)")
    for ax in [axs[0,0],axs[1,0],axs[1,1]]:ax.legend(fontsize=7,frameon=False)
    for ax in axs.flat:ax.axhline(0,color=".7",lw=.5)
    fig.savefig(o/"calibration_profiles.pdf");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.3),layout="constrained")
    ax=axs[0]
    ax.plot(z*1e3,-e/abs(e).max(),label="Historical two-gap first crop")
    az=np.load(args.phase1a/"normalized_iso_z.npy");af=np.load(args.phase1a/"normalized_iso_Ez.npy")
    ax.plot(az*1e3,af,"--",label="Phase I-A differential")
    nativez=native["child0_native_z_m"]-mb["geometry"]["centers_m"][0];nativef=native["child0_native_ez_V_m"]
    ax.plot(nativez*1e3,-nativef/abs(e).max(),".",ms=1,color="#009e73",label="Native refined nodes")
    ax.set(xlabel="Local z (mm)",ylabel="Oriented peak-normalized field");ax.legend(fontsize=7,frameon=False)
    ax=axs[1];ax.semilogy((base["z_m"][:ca["midpoint_index"]]-mb["geometry"]["centers_m"][0])*1e3,
                        np.maximum(abs(base["ez_axis_V_m"][:ca["midpoint_index"]])/abs(e).max(),1e-12))
    ax.axhline(1e-3,ls="--",c=".5",label="0.1% threshold")
    for edge in z[[0,-1]]:ax.axvline(edge*1e3,c="#d55e00",ls=":")
    ax.set(xlabel="Local z (mm)",ylabel="Absolute field / peak",ylim=(1e-6,2),xlim=(-5,4));ax.legend(fontsize=7,frameon=False)
    fig.savefig(o/"rf_support_and_native.pdf");plt.close(fig)
    summary=dict(phase1a_baseline="80bc0ed5f8f08fae502d7245f3fc78bde375d8fd",cases=stats,comparisons=comp,screening_checks=checks,
                 successful_cases=list(cases),failed_attempts=[f.stem for f in (args.solver_dir/"attempts").glob("*.log") if f.stem not in cases],
                 original_attempt_log_sha256=logs,analysis_sha256=sha(Path(__file__)),
                 files_sha256={f.name:sha(f) for f in sorted(o.iterdir()) if f.is_file()},
                 numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__)
    (o/"summary.json").write_text(json.dumps(summary,indent=2,default=lambda v:v.item())+"\n")
    print(json.dumps(checks,indent=2,default=lambda v:v.item()))
    assert all(checks.values()),checks
if __name__=="__main__":main()
