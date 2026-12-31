"""Independent archive checks; run against any results directory from analyze_calibration.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
import numpy as np

DEFAULT=Path(__file__).resolve().parent/"results"
D=Path(os.environ.get("MEMS_RF_PHASE1B_RESULTS",DEFAULT))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(k):return np.load(D/f"{k}_raw_profiles.npz",allow_pickle=False)
def manifest(k):return json.loads((D/f"{k}_manifest.json").read_text())
def trapezoid(z,f):return sum(float(f[i]+f[i+1])*float(z[i+1]-z[i])/2 for i in range(len(z)-1))
def raw_crop(z,e,c):
    # Independent historical midpoint and abs-threshold implementation
    stop=max(i for i,zz in enumerate(z) if zz<=sum(c)/2)
    peak=max(abs(v) for v in e[:stop])
    ids=[i for i,v in enumerate(e[:stop]) if abs(v)>=peak/1000]
    return ids[0],ids[-1],stop,peak
class CalibrationArchive(unittest.TestCase):
    def setUp(self):
        self.s=json.loads((D/"summary.json").read_text())
    def test_integrity_and_provenance(self):
        self.assertEqual(self.s["phase1a_baseline"],"80bc0ed5f8f08fae502d7245f3fc78bde375d8fd")
        self.assertEqual(set(self.s["successful_cases"]),{"esq_single","esq_four","rf_two","rf_two_fine","rf_two_native"})
        for k,h in self.s["files_sha256"].items():self.assertEqual(sha(D/k),h,k)
        for k in self.s["successful_cases"]:
            m=manifest(k)
            self.assertEqual(m["solver"]["particle_steps"],0)
            self.assertEqual(m["raw_sha256"],sha(D/f"{k}_raw_profiles.npz"))
            with load(k) as a:
                self.assertTrue(all(np.isfinite(a[n]).all() for n in a.files))
                self.assertTrue(np.all(np.diff(a["z_m"])>0))
    def test_geometry_and_aperture(self):
        for k in ("esq_single","esq_four"):
            m=manifest(k);g=m["geometry"]
            self.assertEqual(sha(D/f"{k}_geometry.npz"),m["geometry_sha256"])
            with np.load(D/f"{k}_geometry.npz",allow_pickle=False) as a:
                r=g["rod_center_radial_m"]-g["rod_radius_m"]
                self.assertGreaterEqual(r,g["nominal_aperture_m"])
                self.assertAlmostEqual(r,g["clear_aperture_radius_m"],places=12)
                for _,_,lo,hi in a["axis_clearance_brackets"]:
                    self.assertLessEqual(lo-1e-12,r);self.assertLessEqual(r,hi+1e-12)
                xx,yy=np.meshgrid(a["grid_m"],a["grid_m"])
                self.assertTrue(np.all(a["polarity_mask"][:,np.hypot(xx,yy)<g["nominal_aperture_m"]]==0))
                self.assertTrue(all(v==0 for v in g["positive_negative_overlap_sampled"]))
                self.assertGreater(g["adjacent_full_cylinder_surface_separation_m"],0)
    def test_esq_calibration_and_normalized_arrays(self):
        for k in ("esq_single","esq_four"):
            m=manifest(k)
            with load(k) as a:
                z=a["z_m"];dx=m["mesh"]["dx_m"];g=a["ex_plus_V_m"]/dx
                np.testing.assert_array_equal(g,a["gradient_legacy_V_m2"])
                np.testing.assert_array_equal((a["ex_plus_V_m"]-a["ex_minus_V_m"])/(2*dx),a["gradient_centered_V_m2"])
                self.assertLess(np.linalg.norm(g-a["gradient_centered_V_m2"])/np.linalg.norm(g),.001)
                cc=m["geometry"]["centers_m"]
                bounds=[z[0],*[(aa+bb)/2 for aa,bb in zip(cc,cc[1:])],z[-1]]
                for i,s in enumerate(self.s["cases"][k]["lobes"]):
                    mask=(z>=bounds[i])&(z<=bounds[i+1]);gg=g[mask]*(-1)**i
                    self.assertAlmostEqual(max(gg)/m["reference_voltage_V"],s["peak_per_bias_V_m2_per_V"],places=7)
                    self.assertAlmostEqual(trapezoid(z[mask],gg)/max(gg),s["effective_length_m"],places=12)
                if k=="esq_single":
                    np.testing.assert_array_equal(np.load(D/"optimized_esq_z.npy"),z)
                    np.testing.assert_array_equal(np.load(D/"optimized_esq_gradient_signed_peak.npy"),g/max(abs(g)))
    def test_rf_exact_crop_and_signed_integrals(self):
        for k in ("rf_two","rf_two_fine","rf_two_native"):
            m=manifest(k)
            with load(k) as a:
                z,e,p=a["z_m"],a["ez_axis_V_m"],a["phi_V"]
                i,j,mid,peak=raw_crop(z,e,m["geometry"]["centers_m"]);s=self.s["cases"][k]["crop"]
                self.assertEqual([i,j],s["sample_indices"]);self.assertEqual(mid,s["midpoint_index"])
                zz=z[i:j+1];ef=e[i:j+1]
                integ=trapezoid(zz,ef);ab=trapezoid(zz,abs(ef))
                self.assertAlmostEqual(integ,s["signed_integral_V"],places=8)
                self.assertLess(abs(integ-(p[i]-p[j]))/abs(integ),.001)
                self.assertAlmostEqual(trapezoid(z,e),p[0]-p[-1],places=7)
                self.assertAlmostEqual(peak/ab,s["integral_normalization_m_inverse"],places=8)
                self.assertAlmostEqual(657.3317*ab/peak,s["legacy_integral_per_requested_V"],places=12)
                np.testing.assert_allclose(ef[[0,-1]]/peak,s["endpoint_signed_fraction"],rtol=1e-12)
                if k=="rf_two":
                    np.testing.assert_array_equal(np.load(D/"historical_rf_first_gap_z.npy"),zz-m["geometry"]["centers_m"][0])
                    np.testing.assert_array_equal(np.load(D/"historical_rf_first_gap_signed_peak.npy"),ef/peak)
                    np.testing.assert_array_equal(np.load(D/"historical_rf_first_gap_abs_peak.npy"),abs(ef)/peak)
    def test_native_children_and_refinement(self):
        with load("rf_two") as a,load("rf_two_native") as b,load("rf_two_fine") as f:
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
            for i in range(2):
                z,e,p=(b[f"child{i}_native_{k}"] for k in ("z_m","ez_V_m","phi_V"))
                self.assertAlmostEqual(trapezoid(z,e),p[0]-p[-1],places=7)
                self.assertAlmostEqual(z[1]-z[0],manifest("rf_two_native")["mesh"]["dz_m"]/3,places=12)
            self.assertLess(np.linalg.norm(np.interp(a["z_m"],f["z_m"],f["ez_axis_V_m"])-a["ez_axis_V_m"])/np.linalg.norm(a["ez_axis_V_m"]),.01)
        self.assertTrue(all(self.s["screening_checks"].values()))

if __name__=="__main__":
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--results-dir",type=Path,default=D)
    a,rest=p.parse_known_args();D=a.results_dir.resolve()
    unittest.main(argv=[sys.argv[0],*rest])
