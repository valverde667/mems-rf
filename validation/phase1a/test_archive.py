"""Independent numerical archive regression, no Warp import/particle work."""
import argparse
import hashlib
import os
import sys
import json
from pathlib import Path
import unittest
import numpy as np

D=Path(os.environ.get("MEMS_RF_PHASE1A_RESULTS",Path(__file__).resolve().parent/"results"))
S=None

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def map_(key):
    return np.load(D/f"{key}_raw_profiles.npz",allow_pickle=False)

def area(z,f):
    return float(sum((float(f[i])+float(f[i+1]))*(float(z[i+1])-float(z[i]))/2
                     for i in range(len(z)-1)))

class TestFieldArchive(unittest.TestCase):
    def setUp(self):
        global S
        S=json.loads((D/"summary.json").read_text())

    def test_file_hashes_and_provenance(self):
        for name,h in S["files_sha256"].items():
            self.assertEqual(sha(D/name),h,name)
        self.assertEqual(len(S["successful_cases"]),7)
        self.assertEqual(S["failed_attempts"],["esq_fine"])
        for key in S["successful_cases"]:
            m=json.loads((D/f"{key}_manifest.json").read_text())
            self.assertEqual(m["baseline"],S["baseline"])
            self.assertEqual(m["solver"]["particle_steps"],0)
            self.assertEqual(sha(D/f"{key}_raw_profiles.npz"),m["raw_sha256"])
            with map_(key) as a:
                self.assertTrue(all(np.isfinite(a[k]).all() for k in a.files))
                self.assertTrue(np.all(np.diff(a["z_m"])>0))
        self.assertIn("NaN",(D/"esq_fine.log").read_text())

    def test_esq_gradient_signed_area_and_magnitude(self):
        with map_("esq_base") as a:
            m=json.loads((D/"esq_base_manifest.json").read_text())
            dx=m["mesh"]["dx_m"]
            g=(a["ex_plus_V_m"]-a["ex_axis_V_m"])/dx
            np.testing.assert_array_equal(g,a["gradient_onecell_V_m2"])
            z=a["z_m"]
            self.assertGreater(g.max(),0)
            self.assertAlmostEqual(area(z,g),S["cases"]["esq_base"]["signed_area"],places=7)
            np.testing.assert_array_equal(np.load(D/"normed_esq_z.npy"),z)
            np.testing.assert_array_equal(np.load(D/"normed_esq_gradient.npy"),g/g.max())
            err=np.linalg.norm(a["gradient_centered_V_m2"]+a["ygradient_centered_V_m2"][::-1])/np.linalg.norm(a["gradient_centered_V_m2"])
            self.assertLess(err,0.001)
    def test_rf_signed_integral_and_differential_identity(self):
        with map_("rf_base") as a,map_("rf_differential") as b:
            z,e,p=a["z_m"],a["ez_V_m"],a["phi_V"]
            self.assertAlmostEqual(area(z,e),float(p[0]-p[-1]),places=7)
            differential=0.5*(e+e[::-1])
            err=np.linalg.norm(differential-b["ez_V_m"])/np.linalg.norm(b["ez_V_m"])
            self.assertLess(err,0.002)
            # Independently use coordinates of the actual candidate crop.
            zz=np.load(D/"normalized_iso_z.npy")
            f=np.load(D/"normalized_iso_Ez.npy")
            self.assertEqual(float(f.max()),1)
            self.assertTrue(np.all(f>0))
            self.assertTrue(np.allclose(zz,-zz[::-1],rtol=0,atol=1e-13))
            self.assertTrue(zz[0]>z[0] and zz[-1]<z[-1])
            idcs=[int(np.argmin(abs(q-z))) for q in zz]
            expected=-differential[idcs]
            np.testing.assert_array_equal(f,expected/expected.max())
            m=S["cases"]["rf_base"]["differential_lobe"]
            self.assertAlmostEqual(area(zz,expected),m["signed_area"],places=8)
            self.assertAlmostEqual(area(zz,f)*m["integral_normalization_per_m"],1,places=12)
            pd=(p-p[::-1])/2
            self.assertLess(abs(area(zz,expected)-(pd[idcs[-1]]-pd[idcs[0]]))/m["signed_area"],0.01)
            self.assertGreater(area(zz,f)*657.3317,1.30)

    def test_half_voltage_and_mesh(self):
        for kind,field in [("esq","gradient_onecell_V_m2"),("rf","ez_V_m")]:
            with map_(kind+"_base") as a,map_(kind+"_half_voltage") as b:
                err=np.linalg.norm(a[field]-2*b[field])/np.linalg.norm(a[field])
                self.assertLess(err,0.002)
            self.assertLess(S["comparisons"][kind]["mesh_profile_rel_l2"],0.03)
        self.assertTrue(all(S["screening_checks"].values()))

if __name__=="__main__":
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--results-dir",type=Path,default=D)
    a,rest=p.parse_known_args()
    D=a.results_dir.resolve()
    unittest.main(argv=[sys.argv[0],*rest])
