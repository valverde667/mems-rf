"""Independent regression checks on explicit generated or archived results."""
import argparse,hashlib,json,unittest
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import simpson
from multipoles import analytic_checks
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=argparse.ArgumentParser(add_help=False);P.add_argument("--results-dir",type=Path,default=HERE/"results");args,remaining=P.parse_known_args()
BASE=args.results_dir
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest(case):return json.loads((BASE/case/"manifest.json").read_text())
class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary=json.loads((BASE/"esq_summary.json").read_text())
    def test_analytic_fields_and_longitudinal_projection(self):
        self.assertTrue(analytic_checks())
    def test_archive_hashes_and_converged_static_solves(self):
        for item in self.summary["fields"]:
            d=BASE/item["id"];m=manifest(item["id"])
            self.assertEqual(sha(d/"manifest.json"),item["manifest_sha256"])
            self.assertEqual(sha(d/"aperture_fields.npz"),item["aperture_fields_sha256"])
            self.assertEqual(sha(d/"solver.log"),item["log_sha256"])
            self.assertEqual(m["particle_steps"],0);self.assertLessEqual(item["solver_error"],1.001e-8)
            if "geometry_sha256" in item:self.assertEqual(sha(d/"geometry.npz"),item["geometry_sha256"])
    def test_independent_spectrum_from_saved_grid(self):
        th=np.arange(1024)*2*np.pi/1024;r=.53e-3;rp=.55e-3
        points=np.column_stack([r*np.cos(th),r*np.sin(th)]);orders=np.arange(14)
        for item in self.summary["fields"]:
            m=manifest(item["id"]);d=np.load(BASE/item["id"]/"aperture_fields.npz")
            x,y=d["x_m"],d["y_m"]
            ex=d["Ex_V_m"] if "Ex_V_m" in d else d["integrated_Ex_V_m"]
            ey=d["Ey_V_m"] if "Ey_V_m" in d else d["integrated_Ey_V_m"]
            u=RegularGridInterpolator((x,y),ex)(points)
            v=RegularGridInterpolator((x,y),ey)(points)
            c=np.cos(orders[:,None]*th);s=np.sin(orders[:,None]*th)
            A=np.mean(u*c-v*s,axis=1)*(rp/r)**orders;B=np.mean(u*s+v*c,axis=1)*(rp/r)**orders
            q=next(q for q in m["spectra"] if abs(q["r_m"]-r)<1e-12 and q["n"]==1024 and q.get("order",q.get("interpolation_order"))==1)
            np.testing.assert_allclose(A/A[1],q["A_over_A2"],atol=2e-9,rtol=2e-7)
            np.testing.assert_allclose(B/A[1],q["B_over_A2"],atol=2e-9,rtol=2e-7)
    def test_geometry_clear_aperture_connectivity_and_gradient(self):
        for row in self.summary["rows"]:
            if row["mode"]=="infinite_2d":continue
            m=manifest(row["id"]);g=m["geometry"];d=np.load(BASE/row["id"]/"geometry.npz");f=np.load(BASE/row["id"]/"aperture_fields.npz")
            r=g["clear_radius_m"];b=d["axis_clearance_brackets_m"]
            self.assertGreaterEqual(r,.55e-3-1e-12)
            self.assertTrue(np.all(b[:,2]<=r+1e-12) and np.all(b[:,3]>=r-1e-12))
            self.assertEqual(g["overlap_sampled"],[0,0,0])
            self.assertTrue(min(g["same_polarity_prong_contact_pixels"])>0)
            grid=d["grid_m"];mi=len(grid)//2;span=(abs(grid)>=1.24e-3)&(~np.isclose(abs(grid),g["frame_inner_halfwidth_m"],atol=1e-12,rtol=0))
            # The original prong and frame share an ideal face at +/-1.45 mm.
            # Warp's boundary predicate is open at exactly the negative face;
            # verify both adjacent samples without claiming volume overlap.
            masks=d["polarity_masks"]
            self.assertTrue(np.all(masks[0,span,mi]==1))
            self.assertTrue(np.all(masks[2,mi,span]==-1))
            self.assertGreater(g["adjacent_full_cylinder_separation_m"],0)
            self.assertTrue(max(g["rod_outer_extent_sampled_m"])<=g["clip_half_width_m"]+1e-12)
            if row["mode"]=="fixed":self.assertAlmostEqual(r,.55e-3,places=11)
            else:self.assertAlmostEqual(r,1.27e-3-g["rod_radius_m"],places=11)
            grad=f["gradient_centered_V_m2"];z=f["z_m"]
            leff=simpson(grad,x=z)/grad[np.argmax(abs(grad))]
            self.assertAlmostEqual(leff,m["effective_length_m"],places=12)
    def test_optimization_bracket(self):
        inf=self.summary["roots"]["infinite_2d_dx5.0"]
        self.assertTrue(any(1.14<r["ratio"]<1.15 for r in inf["crossings"]))
        for mode in ["literal","fixed"]:
            self.assertTrue(self.summary["roots"][f"{mode}_dx10.0"]["crossings"])
            for key,v in self.summary["roots"].items():
                if key.startswith(mode):
                    for r in v["crossings"]:
                        self.assertLess(r["values"][0]*r["values"][1],0)
                        self.assertTrue(r["bracket"][0]<r["ratio"]<r["bracket"][1])
    def test_rf_topology_antisymmetry_and_fine_native_replay(self):
        source=ROOT/"validation/phase1b/results"
        m=json.loads((source/"rf_two_manifest.json").read_text());bias=[k[1] for k in m["geometry"]["wafer_centers_bias"]]
        self.assertEqual(bias,[0,5000,5000,0])
        f=np.load(BASE/"rf_fine_native/raw_profiles.npz");old=np.load(source/"rf_two_fine_raw_profiles.npz")
        self.assertTrue(all(np.array_equal(f[k],old[k]) for k in old.files))
        self.assertEqual(sha(BASE/"rf_fine_native/raw_profiles.npz"),json.loads((BASE/"rf_fine_native/manifest.json").read_text())["raw_sha256"])
        rf=json.loads((BASE/"rf/rf_derivative.json").read_text())
        for r in rf["root"].values():
            self.assertLess(abs(r["whole_signed_integral_V"]),1e-7)
            self.assertLess(r["e_vs_negative_phi_derivative_rel_l2"],1e-10)
        self.assertLess(rf["root"]["fine"]["antisymmetry_rel_l2"],rf["root"]["base"]["antisymmetry_rel_l2"])
        for c in rf["children"]:
            self.assertLess(c["fine_native_vs_negative_phi_derivative_rel_l2"],1e-10)
            self.assertLess(c["native_coarse_fine_interior_gradient_relative_l2"],c["native_coarse_fine_gradient_relative_l2"])
if __name__=="__main__":
    unittest.main(argv=[__file__,*remaining])
