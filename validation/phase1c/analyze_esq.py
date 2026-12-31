"""Create compact review artifacts from completed static solves; never solve fields."""
import argparse, hashlib, json, re, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multipoles import ring
from scipy.interpolate import RegularGridInterpolator

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def selected(m,r=.53e-3,n=1024,k=1):
    return next(s for s in m["spectra"] if np.isclose(s["r_m"],r,atol=1e-12,rtol=0) and s["n"]==n and s.get("order",s.get("interpolation_order"))==k)
def root(rows,key="A6"):
    rows=sorted(rows,key=lambda d:d["ratio"])
    best=min(rows,key=lambda d:abs(d[key]))
    crossings=[]
    for a,b in zip(rows,rows[1:]):
        if a[key]*b[key]<0:
            crossings.append(dict(ratio=a["ratio"]-a[key]*(b["ratio"]-a["ratio"])/(b[key]-a[key]),bracket=[a["ratio"],b["ratio"]],values=[a[key],b[key]]))
    return dict(best_sample=best["id"],best_sample_ratio=best["ratio"],best_sample_value=best[key],crossings=crossings)
def main(source,out):
    out.mkdir(parents=True,exist_ok=True);records=[];failures=[];rows=[];manifest={}
    for d in sorted((source/"solves").iterdir()):
        log=source/(d.name+".log");logtext=log.read_text(errors="replace") if log.exists() else ""
        residuals=re.findall(r"Error converged to\s+([0-9.Ee+-]+)",logtext)
        mf=d/"manifest.json"
        if not mf.exists() or json.loads(mf.read_text()).get("mode")=="infinite":
            # 3D periodic infinite attempts were not converged and are not used.
            failure=dict(id=d.name,reported_solver_residuals=residuals,reason="not accepted: missing completed manifest or unconverged 3D periodic trial")
            if mf.exists():
                raw=json.loads(mf.read_text())
                failure.update(solver_s=raw.get("solver_s"),wall_s=raw.get("wall_s"),peak_rss_bytes=raw.get("peak_rss_bytes"),fields_sha256=raw.get("fields_sha256"))
                shutil.copy2(mf,out/(d.name+"_failed_manifest.json"))
            failures.append(failure)
            if log.exists(): (out/(d.name+".log")).write_text(logtext.replace(str(Path.home()),"<HOME>").rstrip()+"\n")
            continue
        m=json.loads(mf.read_text());assert sha(d/"fields.npz")==m["fields_sha256"] and m["particle_steps"]==0
        err=m.get("solver_error",float(residuals[-1]) if residuals else np.inf)
        assert err<=1.001e-8,(d,err)
        arr=np.load(d/"fields.npz");x,y=arr["x_m"],arr["y_m"]
        # Preserve the whole relevant aperture and margins, not huge remote 2D vacuum arrays.
        # Original full-field bytes remain immutable in local outputs with source SHA.
        i=np.flatnonzero(abs(x)<=.66e-3);j=np.flatnonzero(abs(y)<=.66e-3)
        raw={k:arr[k] for k in arr.files if k not in ["x_m","y_m","Ex_V_m","Ey_V_m","integrated_Ex_V_m","integrated_Ey_V_m","integrated_Ex_trapezoid_V_m","integrated_Ey_trapezoid_V_m"]}
        raw.update(x_m=x[i],y_m=y[j])
        for k in ("Ex_V_m","Ey_V_m","integrated_Ex_V_m","integrated_Ey_V_m","integrated_Ex_trapezoid_V_m","integrated_Ey_trapezoid_V_m"):
            if k in arr:raw[k]=arr[k][np.ix_(i,j)]
        dest=out/d.name;dest.mkdir(exist_ok=True);np.savez_compressed(dest/"aperture_fields.npz",**raw)
        if (d/"geometry.npz").exists():
            assert sha(d/"geometry.npz")==m["geometry"]["geometry_sha256"];shutil.copy2(d/"geometry.npz",dest/"geometry.npz")
        shutil.copy2(mf,dest/"manifest.json")
        (dest/"solver.log").write_text(logtext.replace(str(Path.home()),"<HOME>").rstrip()+"\n")
        record=dict(id=d.name,source_fields_sha256=m["fields_sha256"],aperture_fields_sha256=sha(dest/"aperture_fields.npz"),manifest_sha256=sha(dest/"manifest.json"),log_sha256=sha(dest/"solver.log"),solver_error=err)
        if (dest/"geometry.npz").exists():record["geometry_sha256"]=sha(dest/"geometry.npz")
        records.append(record);manifest[d.name]=m
        sm=selected(m);dx=m.get("dx_m",m.get("mesh",{}).get("dx_m"));half=m.get("half_extent_m",m.get("mesh",{}).get("z_extent_m",[0,0])[-1])
        row=dict(id=d.name,mode=m["mode"],ratio=m["ratio"],dx_um=round(dx*1e6,5),half_extent_mm=half*1e3,A6=sm["A_over_A2"][5],A10=sm["A_over_A2"][9],A14=sm["A_over_A2"][13],max_skew=max(abs(np.asarray(sm["B_over_A2"]))),max_forbidden=max(abs(np.delete(np.asarray(sm["A_over_A2"]),[1,5,9,13]))),
                 solver_s=m["solver_s"],wall_s=m["wall_s"],peak_rss_bytes=m["peak_rss_bytes"])
        if m["mode"]!="infinite_2d":
            row.update(clear_mm=m["geometry"]["clear_radius_m"]*1000,gradient_per_bias=float(m["peak_gradient_V_m2"]/m["pole_bias_V"]),L_eff_mm=m["effective_length_m"]*1000,peak_grid_field_MV_m=m["peak_grid_field_V_m"]/1e6,dz_um=m["mesh"]["dz_m"]*1e6)
        rows.append(row)
    groups={}
    for mode in ["infinite_2d","literal","fixed"]:
        for dx in sorted({r["dx_um"] for r in rows if r["mode"]==mode}):
            subset=[r for r in rows if r["mode"]==mode and r["dx_um"]==dx and abs(r["half_extent_mm"]-(3 if mode=="infinite_2d" else 3.3476))<1e-4]
            if mode!="infinite_2d":subset=[r for r in subset if r["dz_um"]>55]
            if subset:groups[f"{mode}_dx{dx}"]=root(subset)
    # additional independent refinement with the finest grid and reduced dz
    for mode in ("literal","fixed"):
        subset=[r for r in rows if r["mode"]==mode and r["dx_um"]<9 and r["dz_um"]<40 and abs(r["half_extent_mm"]-3.3476)<1e-4]
        if subset:groups[f"{mode}_joint"]=root(subset)
    # Save all spectra sensitivity as full manifests, and summarize angular, radius and interpolation sensitivity at the best sample.
    sensitivity={}
    for k,v in groups.items():
        m=manifest[v["best_sample"]]
        sensitivity[k]=dict(radii=[dict(r_m=r,A6=selected(m,r=r)["A_over_A2"][5],cubic_A6=selected(m,r=r,k=3)["A_over_A2"][5]) for r in [.385e-3,.44e-3,.495e-3,.53e-3]],
                             angular=[dict(n=n,A6=selected(m,n=n)["A_over_A2"][5]) for n in [256,1024,2048]])
    radius_roots={}
    for mode in ("literal","fixed"):
        for joint in (False,True):
            subset=[r for r in rows if r["mode"]==mode and r["dx_um"]<9 and (r["dz_um"]<40)==joint and abs(r["half_extent_mm"]-3.3476)<1e-4]
            if not subset:continue
            radius_roots[f"{mode}_{'joint' if joint else 'transverse'}"]={}
            for r in [.385e-3,.44e-3,.495e-3,.53e-3]:
                for interp in (1,3):
                    temp=[{**q,"value":selected(manifest[q["id"]],r=r,k=interp)["A_over_A2"][5]} for q in subset]
                    radius_roots[f"{mode}_{'joint' if joint else 'transverse'}"][f"{r*1e3:.3f}_order{interp}"]=root(temp,"value")
    summ=dict(radius_roots=radius_roots,baseline="0291f0b6f6a858061c618ea4082b5842a2433cb1",fields=records,failed_attempts=failures,rows=rows,roots=groups,sensitivity=sensitivity,
              resources=dict(successful=len(rows),sum_solver_s=sum(r["solver_s"] for r in rows),sum_driver_wall_s=sum(r["wall_s"] for r in rows),max_rss_bytes=max(r["peak_rss_bytes"] for r in rows)),analysis_sha256=sha(__file__))
    (out/"esq_summary.json").write_text(json.dumps(summ,indent=2)+"\n")
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for ax,mode,history in zip(axes,["infinite_2d","literal","fixed"],[1.145,1.304,1.304]):
        rs=[r for r in rows if r["mode"]==mode and abs(r["half_extent_mm"]-(3 if mode=="infinite_2d" else 3.3476))<1e-4]
        for dx,joint in sorted({(r["dx_um"],r.get("dz_um",65)<40) for r in rs}):
            q=sorted([r for r in rs if r["dx_um"]==dx and (r.get("dz_um",65)<40)==joint],key=lambda r:r["ratio"])
            lbl=f"{dx:g} µm x/y" + ("; 32.5 µm z" if joint else "")
            ax.plot([r["ratio"] for r in q],[r["A6"] for r in q],"o-",ms=3,label=lbl)
        ax.axhline(0,color="k",lw=.7);ax.axvline(history,ls="--",color="grey",label="historical")
        ax.set(xlabel="$R/r_p$ (nominal)",ylabel="$A_6/A_2$",title=mode.replace("_"," "));ax.legend(fontsize=8)
    fig.savefig(out/"esq_optimization.pdf");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,mode in zip(axes,["literal","fixed"]):
        rs=[r for r in rows if r["mode"]==mode and abs(r["half_extent_mm"]-3.3476)<1e-4]
        for dx,joint in sorted({(r["dx_um"],r["dz_um"]<40) for r in rs}):
            q=sorted([r for r in rs if r["dx_um"]==dx and (r["dz_um"]<40)==joint],key=lambda r:r["ratio"])
            ax.semilogy([r["ratio"] for r in q],[abs(r["A6"]) for r in q],"o-",ms=3,label=f"{dx:g} µm" + ("; z refined" if joint else ""))
        ax.axvline(1.304,color="grey",ls="--",label="historical")
        ax.set(xlabel="$R/r_p$ (nominal)",ylabel="$|A_6/A_2|$",title=mode);ax.legend(fontsize=8)
    fig.savefig(out/"esq_absolute_objective.pdf");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,mode in zip(axes,["literal","fixed"]):
        candidates=[(k,v) for k,v in groups.items() if k.startswith(mode)]; k,v=candidates[-1]
        m=manifest[v["best_sample"]];s=selected(m);n=np.arange(1,15);ax.bar(n-.18,abs(np.asarray(s["A_over_A2"])),.35,label="|normal|");ax.bar(n+.18,abs(np.asarray(s["B_over_A2"])),.35,label="|skew|")
        ax.set_yscale("log");ax.set_ylim(1e-16,2);ax.set_xticks(n);ax.set_title(f"{mode}: best sampled R/rp={m['ratio']:g}");ax.set_xlabel("Multipole order");ax.set_ylabel("Magnitude relative to $A_2$");ax.legend()
    fig.savefig(out/"esq_spectrum.pdf");plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,7),layout="constrained")
    for axrow,mode in zip(axes,["literal","fixed"]):
        k,v=[(k,v) for k,v in groups.items() if k.startswith(mode)][-1]
        dd=np.load(out/v["best_sample"]/"geometry.npz");g=dd["grid_m"]*1e3
        for j,ax in enumerate(axrow):
            ax.imshow(dd["polarity_masks"][j],origin="lower",extent=[g[0],g[-1],g[0],g[-1]],cmap="coolwarm",vmin=-1,vmax=1,interpolation="nearest")
            ax.add_patch(plt.Circle((0,0),.55,fill=False,color="black",ls="--"));ax.set(aspect="equal",xlabel="x (mm)",ylabel="y (mm)",title=f"{mode}, z={dd['z_planes_m'][j]*1e3:.3f} mm")
    fig.savefig(out/"esq_geometry.pdf");plt.close(fig)
    print(json.dumps({"roots":groups,"resources":summ["resources"],"sensitivity":sensitivity},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path);a=p.parse_args();main(a.source,a.out)
