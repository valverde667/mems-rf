"""Read static solver profiles, verify units/normalizations and write review data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import scipy
from scipy.integrate import simpson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))

def integral(f,z):
    return float(np.trapezoid(f,z))

def profile_metrics(f,z,voltage):
    peak=float(np.max(abs(f)))
    assert peak>0 and np.isfinite(peak)
    area=integral(f,z)
    return dict(peak=peak,signed_area=area,absolute_area=integral(abs(f),z),
                simpson_area=float(simpson(f,x=z)),effective_length_m=integral(abs(f),z)/peak,
                peak_per_reference_volt=peak/voltage)

def lobe(z,e,phi,voltage,threshold=1e-3):
    # Orient the field in the accelerating direction; never take the absolute
    # value of the return field. Retain the contiguous threshold region
    # containing the geometric center.
    f=-e
    i=int(np.argmin(abs(z)))
    cutoff=threshold*np.max(f)
    keep=f>=cutoff
    assert keep[i] and cutoff>0
    a=b=i
    while a>0 and keep[a-1]: a-=1
    while b<len(z)-1 and keep[b+1]: b+=1
    zz=z[a:b+1]
    ff=f[a:b+1]
    pp=phi[a:b+1]
    m=profile_metrics(ff,zz,voltage)
    m.update(window_m=[float(zz[0]),float(zz[-1])],samples=len(zz),
             reaches_domain_boundary=bool(a==0 or b==len(z)-1),
             threshold_fraction=threshold, potential_rise_V=float(pp[-1]-pp[0]),
             integral_potential_rel_error=abs(m["signed_area"]-(pp[-1]-pp[0]))/abs(pp[-1]-pp[0]),
             legacy_657_integral_per_requested_V=657.3317*integral(ff/m["peak"],zz),
             integral_normalization_per_m=1/m["effective_length_m"])
    return zz,ff,m

def check_map(d):
    m=json.loads((d/"manifest.json").read_text())
    assert sha(d/"raw_profiles.npz")==m["raw_sha256"]
    assert m["solver"]["particle_steps"]==0
    a={k:v for k,v in np.load(d/"raw_profiles.npz",allow_pickle=False).items()}
    assert all(np.isfinite(v).all() for v in a.values())
    z=a["z_m"]
    assert np.all(np.diff(z)>0) and np.isclose(z[np.argmin(abs(z))],0,atol=1e-12)
    v=m["reference_voltage_V"]
    if m["element"]=="esq":
        g=a["gradient_onecell_V_m2"]
        c=a["gradient_centered_V_m2"]
        stats=profile_metrics(g,z,v)
        stats.update(one_cell_vs_centered_rel_l2=rel(g,c),
                     legacy_division_vs_centered_rel_l2=rel(a["gradient_legacy_V_m2"],c),
                     mirror_z_rel_l2=rel(g[::-1],g),
                     rotated_xy_reflected_z_rel_l2=rel(-a["ygradient_centered_V_m2"][::-1],c),
                     ex_odd_parity_rel_l2=rel(-a["ex_minus_V_m"],a["ex_plus_V_m"]),
                     ey_odd_parity_rel_l2=rel(-a["ey_minus_V_m"],a["ey_plus_V_m"]),
                     on_axis_transverse_field_max_V_m=float(max(np.max(abs(a["ex_axis_V_m"])),np.max(abs(a["ey_axis_V_m"])))),
                     central_gradient_V_m2=float(g[np.argmin(abs(z))]),
                     end_gradient_V_m2=[float(g[0]),float(g[-1])],
                     historical_6_40e6_scale_ratio=6.40e6/stats["peak_per_reference_volt"])
        return a,m,stats
    e,p=a["ez_V_m"],a["phi_V"]
    _,_,rawstats=lobe(z,e,p,v)
    # Reflection swaps the biased/grounded wafers in the same symmetric domain.
    # Antisymmetric potential is the differential +/-V/2 component; the
    # complementary common-mode potential is not discarded from raw evidence.
    assert np.allclose(z,-z[::-1],rtol=0,atol=1e-12)
    ed=(e+e[::-1])/2
    pd=(p-p[::-1])/2
    _,_,diffstats=lobe(z,ed,pd,v)
    zc=a["child_query_z_m"]
    central=abs(z)<=0.000999
    stats=dict(raw=profile_metrics(e,z,v),
               global_potential_drop_V=float(p[0]-p[-1]),
               global_integral_minus_potential_V=integral(e,z)-float(p[0]-p[-1]),
               raw_central_lobe=rawstats,differential_lobe=diffstats,
               raw_central_reflection_rel_l2=rel(e[central][::-1],e[central]),
               raw_full_reflection_rel_l2=rel(e[::-1],e),
               max_axis_transverse_field_V_m=float(max(np.max(abs(a["ex_axis_V_m"])),np.max(abs(a["ey_axis_V_m"])))),
               child_query_vs_root_interp_rel_l2=rel(a["child_query_ez_V_m"],np.interp(zc,z,e)),
               child_integral_minus_potential_V=integral(a["child_query_ez_V_m"],zc)
               -(a["child_query_phi_V"][0]-a["child_query_phi_V"][-1]))
    return a,m,stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument("solver_dir",type=Path)
    p.add_argument("results_dir",type=Path)
    args=p.parse_args()
    dest=args.results_dir
    dest.mkdir(parents=True,exist_ok=False)
    cases={}
    for d in sorted(args.solver_dir.iterdir()):
        if d.is_dir() and (d/"manifest.json").exists():
            cases[d.name]=check_map(d)
            for f in ["manifest.json","raw_profiles.npz"]:
                out=dest/f"{d.name}_{f}"
                shutil.copy2(d/f,out)
    for required in ["esq_base","rf_base","esq_half_voltage","rf_half_voltage"]:
        assert required in cases,required
    stats={k:v[2] for k,v in cases.items()}
    comparisons={}
    for element,field in [("esq","gradient_onecell_V_m2"),("rf","ez_V_m")]:
        base,bm,bs=cases[element+"_base"]
        z=base["z_m"]
        half,hm,hs=cases[element+"_half_voltage"]
        assert np.array_equal(z,half["z_m"])
        ratio=bm["reference_voltage_V"]/hm["reference_voltage_V"]
        result={"voltage_linearity_rel_l2":rel(half[field]*ratio,base[field]),
                "voltage_linearity_max_abs":float(np.max(abs(half[field]*ratio-base[field])))}
        finekey=next((k for k in [element+"_fine",element+"_fine_alt"] if k in cases),None)
        if finekey:
            fine,fm,fs=cases[finekey]
            result.update(fine_case=finekey,mesh_profile_rel_l2=rel(np.interp(z,fine["z_m"],fine[field]),base[field]))
            if element=="esq":
                result.update(peak_rel_change=fs["peak"]/bs["peak"]-1,
                              area_rel_change=fs["signed_area"]/bs["signed_area"]-1,
                              effective_length_rel_change=fs["effective_length_m"]/bs["effective_length_m"]-1)
            else:
                for mode in ["raw_central_lobe","differential_lobe"]:
                    first,second=bs[mode],fs[mode]
                    result[mode]={k+"_rel_change":second[k]/first[k]-1 for k in ["peak","signed_area","effective_length_m"]}
        else:
            result["fine_case"]=None
        comparisons[element]=result
    esq,em,es=cases["esq_base"]
    rf,rm,rs=cases["rf_base"]
    g=esq["gradient_onecell_V_m2"]
    assert g.min()>=-1e-6*g.max()
    z=rf["z_m"]
    e,p=rf["ez_V_m"],rf["phi_V"]
    rz,re,rstats=lobe(z,e,p,rm["reference_voltage_V"])
    dz,de,dstats=lobe(z,(e+e[::-1])/2,(p-p[::-1])/2,rm["reference_voltage_V"])
    # Shape-only arrays in exact legacy filenames; keep new scale calibrations
    # separate and do not inject them into any historical consumer.
    exports={"normed_esq_z.npy":esq["z_m"],"normed_esq_gradient.npy":g/g.max(),
             "normalized_iso_z.npy":dz,"normalized_iso_Ez.npy":de/de.max(),
             "rf_raw_lobe_z.npy":rz,"rf_raw_lobe_Ez_peak_normalized.npy":re/re.max()}
    for name,data in exports.items():
        np.save(dest/name,data)
        assert np.array_equal(np.load(dest/name,allow_pickle=False),data)
    assert np.isclose(np.max(exports["normed_esq_gradient.npy"]),1)
    assert np.isclose(np.max(exports["normalized_iso_Ez.npy"]),1)
    direct=cases["rf_differential"][0]
    assert np.array_equal(z,direct["z_m"])
    comparisons["rf"]["direct_differential_field_rel_l2"]=rel((e+e[::-1])/2,direct["ez_V_m"])
    comparisons["rf"]["direct_differential_potential_rel_l2"]=rel((p-p[::-1])/2,direct["phi_V"])
    comparisons["rf"]["direct_differential_mirror_rel_l2"]=rel(direct["ez_V_m"][::-1],direct["ez_V_m"])
    checks={
        "rf_direct_differential_agreement_lt_0p2pct":comparisons["rf"]["direct_differential_field_rel_l2"]<0.002,
        "esq_centered_vs_onecell_lt_0p1pct":es["one_cell_vs_centered_rel_l2"]<0.001,
        "esq_rotation_symmetry_lt_0p1pct":es["rotated_xy_reflected_z_rel_l2"]<0.001,
        "esq_voltage_linearity_lt_0p2pct":comparisons["esq"]["voltage_linearity_rel_l2"]<0.002,
        "rf_voltage_linearity_lt_0p2pct":comparisons["rf"]["voltage_linearity_rel_l2"]<0.002,
        "rf_raw_lobe_voltage_identity_lt_1pct":rstats["integral_potential_rel_error"]<0.01,
        "rf_diff_lobe_voltage_identity_lt_1pct":dstats["integral_potential_rel_error"]<0.01,
        "rf_diff_window_interior":not dstats["reaches_domain_boundary"],
        "esq_mesh_peak_area_lt_3pct":bool(comparisons["esq"].get("fine_case")) and max(abs(comparisons["esq"]["peak_rel_change"]),abs(comparisons["esq"]["area_rel_change"]))<0.03,
        "rf_mesh_diff_peak_area_lt_3pct":bool(comparisons["rf"].get("fine_case")) and max(abs(comparisons["rf"]["differential_lobe"]["peak_rel_change"]),abs(comparisons["rf"]["differential_lobe"]["signed_area_rel_change"]))<0.03,
    }
    fig,ax=plt.subplots(2,2,figsize=(8.5,6),layout="constrained")
    for name,(a,m,s) in cases.items():
        if name.endswith("half_voltage"): continue
        if name.startswith("esq"):
            ax[0,0].plot(a["z_m"]*1000,a["gradient_onecell_V_m2"]/1e9,label=name)
            ax[1,0].plot(a["z_m"]*1000,(a["gradient_onecell_V_m2"]+a["ygradient_centered_V_m2"][::-1])/1e9,label=name)
        else:
            ax[0,1].plot(a["z_m"]*1000,a["ez_V_m"]/1e6,label=name)
            ax[1,1].plot(a["z_m"]*1000,a["phi_V"]/1000,label=name)
    ax[0,1].plot(z*1000,(e+e[::-1])/2/1e6,"k--",lw=1,label="base differential")
    ax[1,1].plot(z*1000,(p-p[::-1])/2/1000,"k--",lw=1,label="base differential")
    for a,ylabel in zip(ax.flat,["Signed ESQ gradient [kV/mm²]","Signed axial field [MV/m]",
                                "ESQ rotation residual [kV/mm²]","On-axis potential [kV]"]):
        a.set(xlabel="Local z [mm]",ylabel=ylabel)
        a.axhline(0,color=".6",lw=.5)
        a.legend(fontsize=7,frameon=False)
    fig.savefig(dest/"field_profiles.pdf")
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(7.5,3.1),layout="constrained")
    ax[0].plot(esq["z_m"]*1e3,g/g.max(),color="tab:blue")
    ax[1].plot(rz*1e3,re/re.max(),label="raw oriented lobe")
    ax[1].plot(dz*1e3,de/de.max(),label="differential candidate")
    for a,title in zip(ax,["ESQ","RF gap"]):
        a.set(xlabel="Local z [mm]",ylabel="Peak-normalized shape",title=title)
    ax[1].legend(fontsize=7,frameon=False)
    fig.savefig(dest/"normalized_profiles.pdf")
    plt.close(fig)
    # Keep bounded attempt logs, including failures, and exact commands.
    for f in sorted(args.solver_dir.glob("*.log")):
        (dest/f.name).write_text("\n".join(line.rstrip() for line in f.read_text(errors="replace").replace(str(Path.home()),"<HOME>").splitlines())+"\n")
    summary={"baseline":"403266998f1ae511f1aea7e241015fe66d40e8fd",
             "numpy":np.__version__,"scipy":scipy.__version__,"matplotlib":matplotlib.__version__,
             "cases":stats,"comparisons":comparisons,"screening_checks":checks,
             "successful_cases":sorted(cases),"failed_attempts":[f.stem for f in args.solver_dir.glob("*.log") if f.stem not in cases],
             "export_conventions":{"ESQ":"base signed one-cell difference, peak normalized",
              "RF":"base differential component from reflection; peak normalized positive contiguous central lobe; not historical exact",
              "raw_rf":"base oriented central lobe, peak normalized; retains asymmetric boundary reach"},
             "original_attempt_log_sha256":{f.name:sha(f) for f in sorted(args.solver_dir.glob("*.log"))},
             "files_sha256":{f.name:sha(f) for f in sorted(dest.iterdir()) if f.is_file()}}
    (dest/"summary.json").write_text(json.dumps(summary,indent=2,default=lambda x:x.item())+"\n")
    print(json.dumps({"comparisons":comparisons,"checks":checks,"failed_attempts":summary["failed_attempts"]},indent=2,default=lambda x:x.item()))

if __name__=="__main__":
    main()
