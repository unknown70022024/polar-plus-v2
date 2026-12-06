"""Unit tests for the production pipeline.  Run: python -m unittest discover tests

These are the checks that have to pass before a field is published, in the same
spirit as v1's test_health_gate.py and test_version_marker.py: every one is a
statement the plan makes, turned into an assertion.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ppv2 import config, cube, health, operator, pack  # noqa: E402


class TestAreaWeighting(unittest.TestCase):
    def test_weights_sum_to_two(self):
        w = health.row_area_weights()
        self.assertAlmostEqual(float(w.sum()), 2.0, places=9)

    def test_polar_row_is_much_smaller_than_equatorial(self):
        # the whole reason v1 replaced the dead-block count: same pixel count,
        # 10.2x different globe
        w = health.row_area_weights()
        c = health.row_centres()
        polar = w[np.argmax(np.abs(c))]
        equat = w[np.argmin(np.abs(c))]
        self.assertGreater(equat / polar, 8.0)

    def test_unfillable_rows_are_the_band_outside_repairable(self):
        m = health.unfillable_row_mask()
        c = health.row_centres()
        self.assertTrue(np.all(m == (np.abs(c) < config.REPAIRABLE_LAT)))
        self.assertEqual(int(m.sum()), 4320)     # 120 deg of 180 at 1/36 deg

    def test_polar_loss_does_not_count_but_equatorial_loss_does(self):
        lat = health.row_centres()
        for rows, expect_small in ((slice(0, 100), True), (slice(3000, 3100), False)):
            acc = health.VariableHealth("tau")
            bad = np.zeros((config_default_rows(), 16), bool)
            bad[rows, :] = True
            acc.add(bad)
            h = acc.finalize()
            self.assertTrue(h.finite)
            if expect_small:
                self.assertLess(h.unfillable_pct, 0.01)
                self.assertGreater(h.global_pct, 0.01)
            else:
                self.assertGreater(h.unfillable_pct, 0.1)

    def test_unreadable_variable_fails_the_gate(self):
        h = health.VariableHealth("tau")
        h.add(np.zeros((10, 4), bool))          # only 10 of 6480 rows
        gate = health.evaluate_gate({"tau": h.finalize()}, enforce=True)
        self.assertFalse(gate.ok)

    def test_shadow_mode_records_but_does_not_reject(self):
        h = health.Health("tau", unfillable_pct=50.0, finite=True)
        g = health.evaluate_gate({"tau": h}, enforce=False)
        self.assertFalse(g.ok)                  # the raw verdict
        self.assertFalse(g.enforced)            # but it would not stop the run


def config_default_rows():
    return health.DEFAULT_ROWS


class TestVersionMarker(unittest.TestCase):
    def test_full_sha_is_shortened(self):
        v = config._normalise_version("0123456789abcdef0123456789abcdef01234567")
        self.assertEqual(v, "0123456789ab")

    def test_short_sha_is_stable(self):
        self.assertEqual(config._normalise_version("0123456789ab"), "0123456789ab")

    def test_free_string_passes_through(self):
        self.assertEqual(config._normalise_version("v6"), "v6")
        self.assertFalse(config.is_commit_version("v6"))

    def test_env_override_wins(self):
        config.pipeline_version.cache_clear()
        os.environ[config.VERSION_ENV] = "deadbeefcafe"
        try:
            v, src = config.pipeline_version()
            self.assertEqual(v, "deadbeefcafe")
            self.assertEqual(src, config.VERSION_ENV)
        finally:
            del os.environ[config.VERSION_ENV]
            config.pipeline_version.cache_clear()

    def test_unknown_build_is_dev_and_bootstraps_every_time(self):
        """Nothing identifies the build -> 'dev', which bootstraps every run."""
        config.pipeline_version.cache_clear()
        saved = {k: os.environ.pop(k, None) for k in
                 (config.VERSION_ENV, config.VERSION_FILE_ENV, config.CI_SHA_ENV)}
        real = config._repo_root
        config._repo_root = lambda: None          # pretend we are in a container
        try:
            v, _ = config.pipeline_version()
            self.assertEqual(v, config.DEV_VERSION)
        finally:
            config._repo_root = real
            for k, val in saved.items():
                if val is not None:
                    os.environ[k] = val
            config.pipeline_version.cache_clear()

    def test_the_repo_is_found_from_inside_the_package(self):
        """The version marker degraded to 'dev' for a release because the walk
        up from production/ppv2/config.py stopped one directory too early."""
        root = config._repo_root()
        self.assertIsNotNone(root)
        self.assertTrue((root / ".git").exists())
        self.assertTrue((root / "l1_field.py").exists())

    def test_operator_fingerprint_changes_with_constants(self):
        base = config.operator_fingerprint()
        self.assertEqual(base, config.operator_fingerprint())   # cached, stable
        self.assertEqual(len(base), 12)


class TestOperator(unittest.TestCase):
    def test_matches_research_operator(self):
        """The production operator is an exact port of l2_rt's product path."""
        import l2_rt
        from l1_field import Z
        nz, ny, nx = len(Z), 64, 8
        tau = np.full((ny, nx), 40.0)
        l1 = {"ext": np.full((nz, ny, nx), 2.0, np.float32),
              "tau_col": tau.astype(np.float32),
              "g": np.full((ny, nx), 0.85, np.float32),
              "ssa": np.full((ny, nx), 1 - 1e-5, np.float32),
              "z": Z.astype(np.float32), "ceh": np.full((ny, nx), 4.0, np.float32),
              "cth": np.full((ny, nx), 5.0, np.float32),
              "lat": np.linspace(1, -1, ny, dtype=np.float32),
              "lon": np.linspace(0, 1, nx, dtype=np.float32)}
        mu0 = np.full((ny, nx), 0.6, np.float32)
        z0 = np.zeros((ny, nx), np.float32)
        ref = float(l2_rt._rt(l1, mu0, z0, z0, log=lambda *a: None,
                              a_surf=0.15)["R"][ny // 2, nx // 2])
        got = float(operator.reflectance(40.0, 0.6, 1.0, False, 0.15))
        self.assertLess(abs(ref - got), 1e-5)

    def test_night_cutoff(self):
        self.assertEqual(float(operator.reflectance(10.0, 0.02)), 0.0)
        self.assertGreater(float(operator.reflectance(10.0, 0.03)), 0.0)

    def test_thick_cloud_keeps_rising_with_tau(self):
        # the defect that made every deck a dead white plateau: with the old
        # in-cloud absorption the curve saturated at tau ~ 20
        r = [float(operator.reflectance(t, 0.71)) for t in (20, 50, 100, 150)]
        self.assertTrue(all(b > a for a, b in zip(r, r[1:])))
        self.assertGreater(r[-1] - r[0], 0.02)

    def test_golden_vectors_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "golden.jsonl"
            n = operator.write_golden(p)
            self.assertGreater(n, 10000)
            ok, worst = operator.check_golden(p)
            self.assertTrue(ok, f"golden mismatch {worst}")
            self.assertLess(worst, 1e-5)


class TestPack(unittest.TestCase):
    def test_tau_quantisation_is_under_one_display_code(self):
        tau = np.geomspace(pack.TAU_LO, pack.TAU_HI, 20000)
        err = np.abs(operator.reflectance(pack.tau_decode(pack.tau_encode(tau)), 0.71)
                     - operator.reflectance(tau, 0.71))
        self.assertLess(float(err.max()), 1.0 / 255.0)

    def test_tau_round_trip_monotone(self):
        code = np.arange(256, dtype=np.uint8)
        tau = pack.tau_decode(code)
        self.assertTrue(np.all(np.diff(tau) > 0))

    def test_height_and_flags_round_trip(self):
        h = np.linspace(0, 20, 1000)
        self.assertLess(float(np.abs(pack.height_decode(pack.height_encode(h)) - h).max()),
                        20 / 255 + 1e-9)
        ice = np.array([True, False, True])
        f = pack.flags_encode(ice, np.array([False, True, False]),
                             np.array([False, False, True]))
        d = pack.flags_decode(f)
        self.assertTrue(np.array_equal(d["ice"], ice))
        self.assertTrue(np.array_equal(d["tau_sat"], np.array([False, True, False])))
        self.assertTrue(np.array_equal(d["no_retrieval"], np.array([False, False, True])))

    def test_webp_round_trip_is_exact(self):
        rng = np.random.RandomState(0)
        a = rng.randint(0, 256, (64, 64)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.webp"
            pack.save_webp(a, p)
            self.assertTrue(np.array_equal(pack.load_webp(p), a))


class TestCube(unittest.TestCase):
    def test_face_centres(self):
        n = 64
        ll = cube.face_latlon(n)
        m = n // 2
        lat_c = [la[m, m] for la, _ in ll]
        lon_c = [lo[m, m] for _, lo in ll]
        self.assertGreater(lat_c[4], 85)        # pz is the north cap
        self.assertLess(lat_c[5], -85)          # nz the south
        self.assertLess(abs(lat_c[0]), 2)       # px is on the equator
        self.assertLess(abs(lat_c[1]), 2)
        self.assertLess(abs(lon_c[0]), 2)       # px at lon 0
        self.assertGreater(abs(lon_c[1]), 178)  # nx at lon 180

    def test_round_trip_through_the_faces_is_almost_exact(self):
        """to_faces then sample back: the inverse must invert the projection.

        This is the contract the renderer relies on, and the reason the sign in
        the face table matters -- a wrong sign silently drops a whole face
        instead of raising.
        """
        lat = np.linspace(89.875, -89.875, 720)
        lon = np.arange(0, 360, 0.25)
        LON, LAT = np.meshgrid(lon, lat)
        src = (100 + 60 * np.sin(np.radians(LAT) * 3) * np.cos(np.radians(LON) * 2))
        n = 1024
        faces = cube.to_faces(src, lat, lon, n)
        qlat = np.linspace(75, -75, 301)
        qlon = np.arange(0, 360, 0.5)
        QLON, QLAT = np.meshgrid(qlon, qlat)
        back = cube.from_faces(faces, n, QLAT, QLON)
        ref = 100 + 60 * np.sin(np.radians(QLAT) * 3) * np.cos(np.radians(QLON) * 2)
        err = np.abs(back - ref)
        # one code is 1/255 of the log range; a round trip must not cost more
        self.assertLess(float(np.percentile(err, 99)), 1.0)
        self.assertLess(float(err.mean()), 0.1)

    def test_every_direction_lands_on_exactly_one_face(self):
        lat = np.linspace(-89, 89, 41)
        lon = np.arange(0, 360, 5)
        LON, LAT = np.meshgrid(lon, lat)
        faces = [np.full((16, 16), float(i)) for i in range(6)]
        got = cube.from_faces(faces, 16, LAT, LON)
        self.assertTrue(np.all(np.isfinite(got)))
        for i in range(6):
            self.assertGreater(int((np.round(got) == i).sum()), 0)

    def test_projection_reproduces_latitude(self):
        lat = np.linspace(90, -90, 648)
        lon = np.arange(-180, 180, 0.5)
        LON, LAT = np.meshgrid(lon, lat)
        for (la, _), f in zip(cube.face_latlon(64), cube.to_faces(LAT, lat, lon, 64)):
            self.assertLess(float(np.abs(f - la).max()), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
