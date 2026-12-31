"""Archive-only RF derivative diagnostic; no solver or production stitching."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def deriv(z,e):return np.gradient(e,z,edge_order=2)
def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def compare(z,e,w,f):
    keep=(z>=w[0])&(z<=w[-1])
    return rel(e[keep],np.interp(z[keep],w,f))
def first_crop(z,e,centers):
    i=np.flatnonzero(z<=np.mean(centers))[-1]
    sel=np.flatnonzero(abs(e[:i])>=.001*max(abs(e[:i])))
    return [float(z[sel[0]]),float(z[sel[-1]])]
def main(source,out,fine_native=None):
    out.mkdir(parents=True,exist_ok=True)
    manifests={k:json.loads((source/f"{k}_manifest.json").read_text()) for k in ["rf_two","rf_two_fine","rf_two_native"]}
    d={k:np.load(source/f"{k}_raw_profiles.npz") for k in manifests}
    hashes={k:hashlib.sha256((source/f"{k}_raw_profiles.npz").read_bytes()).hexdigest() for k in d}
    assert all(hashes[k]==manifests[k]["raw_sha256"] for k in d)
    centers=np.array(manifests["rf_two"]["geometry"]["centers_m"]);mid=centers.mean()
    b=d["rf_two_native"];f=d["rf_two_fine"]
    fn=None;fm=None
    if fine_native is not None:
        fm=json.loads((fine_native/"manifest.json").read_text())
        fn=np.load(fine_native/"raw_profiles.npz")
        hashes["fine_native"]=hashlib.sha256((fine_native/"raw_profiles.npz").read_bytes()).hexdigest()
        assert hashes["fine_native"]==fm["raw_sha256"]
        assert all(np.array_equal(fn[k],f[k]) for k in f.files)

    assert np.array_equal(b["ez_axis_V_m"],d["rf_two"]["ez_axis_V_m"])
    roots={}
    for k,arr in [("base",b),("fine",f)]:
        z,e,p=arr["z_m"],arr["ez_axis_V_m"],arr["phi_V"]
        g=deriv(z,e);peak=np.max(abs(e));rot=2*mid-z
        mask=(rot>=z[0])&(rot<=z[-1])
        # Mirror comparison only over common longitudinal domain.
        left,right=first_crop(z,e,centers)
        sec=np.flatnonzero((z>=mid)&(abs(e)>=.001*max(abs(e[z>=mid]))))
        inner=(z>=centers[0]+1.7e-3)&(z<=centers[1]-1.7e-3)
        middle=np.argmin(abs(z-mid))
        roots[k]=dict(z=z,e=e,g=g,p=p,cut=[left,right,float(z[sec[0]]),float(z[sec[-1]])],
                      metrics=dict(e_peak=float(peak),g_peak=float(max(abs(g))),midpoint_field_fraction=float(np.interp(mid,z,e)/peak),
                       antisymmetry_rel_l2=rel(e[mask],-np.interp(rot[mask],z,e)),derivative_even_rel_l2=rel(g[mask],np.interp(rot[mask],z,g)),
                       interior_max_field_fraction=float(max(abs(e[inner]))/peak),whole_signed_integral_V=float(np.trapezoid(e,x=z)),
                       e_vs_negative_phi_derivative_rel_l2=rel(e[1:-1],-deriv(z,p)[1:-1]),
                       derivative_vs_phi_second_rel_l2=rel(g[2:-2],-deriv(z,deriv(z,p))[2:-2])))
    rb,rf=roots["base"],roots["fine"]
    interfaces=manifests["rf_two_native"]["geometry"]["native_children"]
    res=dict(source_sha256=hashes,root={k:{**v["metrics"],"crop_boundaries_m":v["cut"]} for k,v in roots.items()},
             root_coarse_fine_e_relative_l2=compare(rb["z"],rb["e"],rf["z"],rf["e"]),
             root_coarse_fine_gradient_relative_l2=compare(rb["z"],rb["g"],rf["z"],rf["g"]),children=[])
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,layout="constrained")
    for ax,qty,scale,label in [(axes[0],"e",1e6,"Signed $E_z$ (MV/m)"),(axes[1],"g",1e9,"$dE_z/dz$ (GV/m²)")]:
        for k,root in roots.items():ax.plot(root["z"]*1e3,root[qty]/scale,label=k,zorder=2)
        for i,c in enumerate(interfaces):
            for z0 in c["z_extent_m"]:ax.axvline(z0*1e3,color="purple",ls=":",lw=.9,label="actual child edge" if i==0 and z0==c["z_extent_m"][0] else None)
            for z0 in c["requested_z_extent_m"]:ax.axvline(z0*1e3,color="grey",ls="--",lw=.8,label="requested child edge" if i==0 and z0==c["requested_z_extent_m"][0] else None)
        for j,z0 in enumerate(rb["cut"]):ax.axvline(z0*1e3,color="orange",ls="-.",lw=.8,label="0.1% extraction edge" if j==0 else None)
        ax.axvline(mid*1e3,color="black",lw=.7,label="gap midpoint");ax.set_ylabel(label);ax.legend(fontsize=8,ncol=3)
    axes[-1].set_xlabel("z (mm)");fig.savefig(out/"rf_full_signed_derivative.pdf");plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for i,c in enumerate(interfaces):
        zn,en,pn=[b[f"child{i}_native_{j}"] for j in ["z_m","ez_V_m","phi_V"]]
        gn=deriv(zn,en)
        zq,eq=[b[f"child{i}_query_{j}"] for j in ["z_m","ez_V_m"]]
        zf,ef=[f[f"child{i}_query_{j}"] for j in ["z_m","ez_V_m"]]
        gq,gf=deriv(zq,eq),deriv(zf,ef)
        # Linear interpolation of native E vs interpolation of native derivative
        ni=np.interp(zq,zn,en);gni=deriv(zq,ni)
        # Compare only inside the requested interval; edge errors reported separately.
        interior=(zq>=zq[0]+2*(zq[1]-zq[0]))&(zq<=zq[-1]-2*(zq[1]-zq[0]))
        gref=np.interp(zq,zn,gn)
        rawmask=(rb["z"]>=zn[0])&(rb["z"]<=zn[-1])
        metrics=dict(child=i,native_extent_m=c["z_extent_m"],requested_extent_m=c["requested_z_extent_m"],
          native_vs_negative_phi_derivative_rel_l2=rel(en[1:-1],-deriv(zn,pn)[1:-1]),
          derivative_vs_phi_second_rel_l2=rel(gn[2:-2],-deriv(zn,deriv(zn,pn))[2:-2]),
          native_to_query_e_relative_l2=rel(ni,eq),
          native_gradient_vs_query_relative_l2=rel(gq[interior],gref[interior]),
          interpolation_then_derivative_vs_query_relative_l2=rel(gq[interior],gni[interior]),
          coarse_fine_query_gradient_relative_l2=compare(zq[interior],gq[interior],zf,gf),
          root_vs_native_gradient_relative_l2=rel(rb["g"][rawmask],np.interp(rb["z"][rawmask],zn,gn)),
          native_gradient_peak=float(max(abs(gn))),query_gradient_peak=float(max(abs(gq))),fine_query_gradient_peak=float(max(abs(gf))),
          actual_native_end_gradient=float(gn[-1]),actual_native_start_gradient=float(gn[0]))
        if fn is not None:
            zw,ew,pw=[fn[f"child{i}_native_{j}"] for j in ["z_m","ez_V_m","phi_V"]]
            gw=deriv(zw,ew)
            keep=(zn>=zw[0])&(zn<=zw[-1])
            keep_inner=keep&(zn>zn[0]+4*(zn[1]-zn[0]))&(zn<zn[-1]-4*(zn[1]-zn[0]))&(zn>zw[0]+4*(zw[1]-zw[0]))&(zn<zw[-1]-4*(zw[1]-zw[0]))
            gg=np.interp(zn,zw,gw)
            fine_root_edges=np.interp(zw[[0,-1]],rf["z"],rf["g"])
            base_root_edges=np.interp(zn[[0,-1]],rb["z"],rb["g"])
            metrics.update(fine_native_extent_m=zw[[0,-1]].tolist(),fine_native_nodes=len(zw),fine_native_gradient_peak=float(max(abs(gw))),
                           native_coarse_fine_gradient_relative_l2=rel(gn[keep],gg[keep]),native_coarse_fine_interior_gradient_relative_l2=rel(gn[keep_inner],gg[keep_inner]),
                           fine_native_gradient_edges=gw[[0,-1]].tolist(),fine_root_gradient_at_native_edges=fine_root_edges.tolist(),
                           base_native_gradient_edges=gn[[0,-1]].tolist(),base_root_gradient_at_native_edges=base_root_edges.tolist(),
                           fine_native_vs_negative_phi_derivative_rel_l2=rel(ew[1:-1],-deriv(zw,pw)[1:-1]))
        res["children"].append(metrics)
        for j,(qty,scale) in enumerate([("field",1e6),("gradient",1e9)]):
            ax=axes[j,i]; ax.plot(rb["z"]*1e3,(rb["e"] if j==0 else rb["g"])/scale,".-",ms=2,label="root base")
            ax.plot(rf["z"]*1e3,(rf["e"] if j==0 else rf["g"])/scale,label="root fine")
            ax.plot(zn*1e3,(en if j==0 else gn)/scale,label="native child",lw=1.2)
            ax.plot(zq*1e3,(eq if j==0 else gq)/scale,"--",label="base query")
            ax.plot(zf*1e3,(ef if j==0 else gf)/scale,":",label="fine query")
            if fn is not None:
                ax.plot(zw*1e3,(ew if j==0 else gw)/scale,label="fine native",lw=1.0,color="darkorange")
                for q in zw[[0,-1]]:ax.axvline(q*1e3,color="darkorange",ls=":",lw=.8)
            for q in c["z_extent_m"]:ax.axvline(q*1e3,color="purple",ls=":")
            for q in c["requested_z_extent_m"]:ax.axvline(q*1e3,color="grey",ls="--")
            ax.set_xlim((zn[0]-.35e-3)*1e3,(zn[-1]+.35e-3)*1e3);ax.set_xlabel("z (mm)")
            ax.set_title(f"Gap {i+1}: {qty}");ax.set_ylabel("MV/m" if j==0 else "GV/m²");ax.legend(fontsize=7)
    fig.savefig(out/"rf_native_derivative.pdf");plt.close(fig)
    (out/"rf_derivative.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path);p.add_argument("--fine-native",type=Path);a=p.parse_args();main(a.source,a.out,a.fine_native)
