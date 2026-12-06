"""Tests for the parts a field cannot be published without.

Three of these are statements the plan makes that would otherwise be hopes:

  * reading a granule in bands gives the same codes as reading it in one piece
    (otherwise the global product and the research product could disagree);
  * a candidate smaller than the last accepted file is skipped, and the walk
    retries without the filter rather than losing the newest real file;
  * the publish floor is a *version* decision, so a new build replaces the data
    it exists to fix -- once, and never with data older than the search window.

Run: python -m unittest discover -s tests
"""
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ppv2 import build, config, fetch, mosaic, publish, reader  # noqa: E402

UTC = timezone.utc


# ---------------------------------------------------------------------------
# A synthetic granule with the same layout as a real one
# ---------------------------------------------------------------------------
def make_granule(path: Path, ny: int = 36, nx: int = 72) -> dict:
    import h5py

    lat = 90.0 - (np.arange(ny) + 0.5) * (180.0 / ny)
    lon = (np.arange(nx) + 0.5) * (360.0 / nx)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    wave = np.sin(np.radians(LAT) * 4.0) * np.cos(np.radians(LON) * 3.0)
    cloudy = wave > 0.15
    tau = np.where(cloudy, 2.0 + 60.0 * np.abs(wave), np.nan)
    ice = np.where(cloudy, (LAT < 0).astype(np.int16), 0)

    phase = np.where(cloudy, 2, 4).astype(np.uint8)          # 2 ice / 4 clear
    with h5py.File(path, "w") as h:
        h["lat"] = lat.astype(np.float32)
        h["lon"] = lon.astype(np.float32)

        def put(name, values, fill, dtype):
            raw = np.zeros((1, ny, nx), dtype)
            ok = np.isfinite(values)
            raw[0][ok] = np.round(values[ok]).astype(dtype)
            raw[0][~ok] = fill
            h[name] = raw

        put("cloud_optical_depth", tau / 0.01, 65535, np.uint16)
        put("cloud_top_height", np.where(cloudy, 6.0 + tau / 30.0, np.nan) / 0.001,
            65535, np.uint16)
        put("cloud_bottom_height", np.where(cloudy, 1.0, np.nan) / 0.001, 65535,
            np.uint16)
        put("cloud_eff_height", np.where(cloudy, 3.0, np.nan) / 0.001, 65535,
            np.uint16)
        put("surface_type", np.full((ny, nx), 10.0), 255, np.uint8)
        h["cloud_phase"] = phase[None]
        h["cloud_phase"].attrs["note"] = "2 ice, 4 clear, 127 fill"
        h["cloud_phase"][0][~cloudy] = 4
        h["cloud_phase"][0][cloudy & (ice == 2)] = 2
        h["cloud_phase"][0][cloudy & (ice == 0)] = 3
    return {"lat": lat, "lon": lon, "cloudy": cloudy}


class TestReaderBands(unittest.TestCase):
    def test_bands_cover_every_row_once(self):
        got = list(reader.bands(100, 30))
        self.assertEqual(got, [(0, 30), (30, 60), (60, 90), (90, 100)])
        self.assertEqual(list(reader.bands(0, 30)), [])

    def test_short_file_is_one_band(self):
        self.assertEqual(list(reader.bands(5, 360)), [(0, 5)])


class TestMosaicBanding(unittest.TestCase):
    """The whole point of the band loop: it must not change the output."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "granule.nc"
        cls.info = make_granule(cls.path)
        cls.whole = mosaic.codes_global(cls.path, band_rows=36, divisor=1,
                                        log=lambda *a, **k: None)
        cls.banded = mosaic.codes_global(cls.path, band_rows=7, divisor=1,
                                         log=lambda *a, **k: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_codes_do_not_depend_on_band_size(self):
        """tau, flags and albedo must be identical however the globe is cut."""
        for name in ("tau", "flags", "albedo"):
            a = getattr(self.whole, name).codes
            b = getattr(self.banded, name).codes
            self.assertTrue(np.array_equal(a, b), f"{name} 随分带方式变化")

    def test_heights_only_differ_where_there_was_no_height(self):
        """Heights are nearest-filled, so a band edge can pick a different
        neighbour -- but only for pixels that had no retrieval of their own.
        Every cloud pixel keeps its own value, which is why this is allowed."""
        cloudy = self.info["cloudy"]
        for name in ("cth", "cbh"):
            a = getattr(self.whole, name).codes
            b = getattr(self.banded, name).codes
            diff = a != b
            self.assertFalse(np.any(diff & cloudy),
                             f"{name} 在有反演的像素上随分带变化")
            self.assertLess(float(diff.mean()), 0.25)

    def test_health_does_not_depend_on_band_size(self):
        for name, h in self.whole.health.items():
            self.assertAlmostEqual(h.unfillable_pct,
                                   self.banded.health[name].unfillable_pct,
                                   places=9, msg=name)

    def test_gate_is_clean_on_a_complete_file(self):
        from ppv2.health import evaluate_gate
        g = evaluate_gate(self.whole.health, enforce=True)
        self.assertTrue(g.ok, g.summary())

    def test_missing_tau_over_cloud_is_a_failure(self):
        """A cloud with no optical depth is loss; a clear pixel's fill is not."""
        import h5py
        from ppv2.health import evaluate_gate

        bad = Path(self.tmp.name) / "granule_bad.nc"
        with h5py.File(self.path, "r") as src, h5py.File(bad, "w") as dst:
            for k in src:
                dst[k] = src[k][:]
            tau = dst["cloud_optical_depth"][:]
            phase = dst["cloud_phase"][:]
            # wipe a band of latitudes where the file says there is cloud
            rows = slice(10, 20)
            tau[0, rows][phase[0, rows] != 4] = 65535
            dst["cloud_optical_depth"][...] = tau
        planes = mosaic.codes_global(bad, band_rows=9, divisor=1,
                                     log=lambda *a, **k: None)
        g = evaluate_gate(planes.health, enforce=True)
        self.assertFalse(g.ok)
        self.assertGreater(planes.health["tau"].unfillable_pct, 5.0)

    def test_clear_sky_fill_is_not_counted_as_loss(self):
        """The defect that rejected every real file: clear pixels have no tau."""
        tau = np.asarray(self.whole.tau.codes)
        clear = tau == 0
        self.assertGreater(clear.mean(), 0.3)          # most of the globe
        self.assertLess(self.whole.health["tau"].unfillable_pct, 0.01)

    def test_halving_is_a_block_average(self):
        halved = mosaic.codes_global(self.path, band_rows=12, divisor=2,
                                     log=lambda *a, **k: None)
        self.assertEqual(halved.cth.codes.shape, (18, 36))
        self.assertEqual(halved.tau.codes.shape, (36, 72))

    def test_halve_plane_matches_the_naive_mean(self):
        rng = np.random.default_rng(3)
        a = rng.normal(100, 10, (40, 24)).astype(np.float32)
        got = mosaic.halve_plane(a, 2)
        want = a.reshape(20, 2, 12, 2).mean(axis=(1, 3))
        self.assertTrue(np.allclose(got, want, atol=1e-4))

    def test_halve_plane_ignores_nan(self):
        row = [1.0, 3.0, np.nan, 5.0]
        a = np.array([row, row], np.float32)
        np.testing.assert_allclose(mosaic.halve_plane(a, 2), [[2.0, 5.0]])

    def test_coarse_axis_sits_between_the_blocks(self):
        lat = np.array([10.0, 8.0, 6.0, 4.0])
        hlat, _ = mosaic.coarse_axes(lat, np.array([0.0, 1.0]), 2)
        np.testing.assert_allclose(hlat, [9.0, 5.0])


class TestFlagsAgreeWithTheGate(unittest.TestCase):
    """The published no-retrieval flag and the gate must count the same thing.

    Otherwise the product either hides a gap the gate knows about, or flags
    data it accepted -- and the client has no way to tell which.
    """

    def test_flag_equals_the_gates_invalid_masks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "g.nc"
            make_granule(path)
            out = mosaic.band_codes(mosaic_read(path))
            gate_masks = out["masks"]["phase"] | out["masks"]["tau"]
            flagged = (out["flags"] & config.FLAG_NO_RETRIEVAL).astype(bool)
            self.assertTrue(np.array_equal(flagged, gate_masks))

    def test_the_flag_is_not_dead(self):
        """It has to be settable: a fill-only definition can never fire,
        because every pixel that reaches the encoder already has a finite tau."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "g.nc"
            make_granule(path)
            import h5py
            with h5py.File(path, "a") as h:
                phase = h["cloud_phase"][:]
                tau = h["cloud_optical_depth"][:]
                rows = slice(8, 16)
                cloud = phase[0, rows] != 4
                tau[0, rows][cloud] = 65535
                h["cloud_optical_depth"][...] = tau
            out = mosaic.band_codes(mosaic_read(path))
            flagged = (out["flags"] & config.FLAG_NO_RETRIEVAL).astype(bool)
            self.assertGreater(float(flagged.mean()), 0.05)


def mosaic_read(path):
    """Read a whole (small) granule the way production does."""
    from ppv2 import reader
    with reader.open_source(path) as (h, lat, lon):
        f = reader.read_band(h, mosaic.VARIABLES, 0, lat.size, lon.size,
                             log=lambda *a, **k: None)
        f["lat"], f["lon"] = lat, lon
    return f


class TestBuild(unittest.TestCase):
    def test_manifest_is_the_shape_the_client_reads(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "g.nc"
            make_granule(path)
            planes = mosaic.codes_global(path, band_rows=18, divisor=1,
                                         log=lambda *a, **k: None)
            root = build.build(planes, Path(d) / "out", "https://example.org/x",
                               timestamp=datetime(2026, 11, 22, 17, tzinfo=UTC),
                               levels=("L0",))
            self.assertEqual(root["timestamp"], "20261122_170000")
            self.assertEqual(root["baseUrl"], "https://example.org/x/cloudfield/")
            self.assertEqual(root["faces"], list(config.FACES))
            self.assertEqual(len(root["operator"]), 12)
            self.assertIn("tau_range", root["encoding"])
            out = Path(d) / "out"
            self.assertTrue((out / "root.json").is_file())
            self.assertEqual(len(list((out / "L0" / "tau").glob("*.webp"))), 6)
            self.assertGreater(root["bytes_total"], 0)


class TestGateDefault(unittest.TestCase):
    def test_gate_is_shadow_by_default(self):
        """The default must not enforce: the thresholds are placeholders."""
        import importlib
        import os
        saved = os.environ.pop("PPV2_GATE_ENFORCE", None)
        try:
            importlib.reload(config)
            self.assertFalse(config.GATE_ENFORCE)
            os.environ["PPV2_GATE_ENFORCE"] = "1"
            importlib.reload(config)
            self.assertTrue(config.GATE_ENFORCE)
        finally:
            if saved is None:
                os.environ.pop("PPV2_GATE_ENFORCE", None)
            else:
                os.environ["PPV2_GATE_ENFORCE"] = saved
            importlib.reload(config)


class TestFetch(unittest.TestCase):
    def test_url_matches_a_known_good_granule(self):
        u = fetch.url_for(datetime(2026, 11, 22, 17, tzinfo=UTC))
        self.assertTrue(u.endswith(
            "/2026/11/22/satcorps-gcc.v02b.geoleo.glob-comp.2026326.1700.3km.nc"))

    def test_parse_ts_accepts_both_widths(self):
        self.assertEqual(fetch.parse_ts("20261122_1700"),
                         datetime(2026, 11, 22, 17, tzinfo=UTC))
        self.assertEqual(fetch.parse_ts("20261122_170000"),
                         datetime(2026, 11, 22, 17, tzinfo=UTC))
        self.assertIsNone(fetch.parse_ts("2026-11-22"))
        self.assertIsNone(fetch.parse_ts(""))

    def test_floor_of_a_new_build_ignores_the_live_timestamp_once(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        root = {"timestamp": "20261206_090000", "version": "aaaaaaaaaaaa"}
        floor = fetch.resolve_floor("https://x", "bbbbbbbbbbbb", now=now,
                                    root=root)
        self.assertTrue(floor.bootstrap)
        self.assertLess(floor.when, now - timedelta(hours=40))
        self.assertFalse(floor.blocks(now - timedelta(hours=3)))

    def test_floor_of_the_same_build_is_the_live_timestamp(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        root = {"timestamp": "20261206_090000", "version": "aaaaaaaaaaaa"}
        floor = fetch.resolve_floor("https://x", "aaaaaaaaaaaa", now=now,
                                    root=root)
        self.assertFalse(floor.bootstrap)
        self.assertEqual(floor.when, datetime(2026, 12, 6, 9, tzinfo=UTC))
        self.assertTrue(floor.blocks(datetime(2026, 12, 6, 9, tzinfo=UTC)))
        self.assertFalse(floor.blocks(datetime(2026, 12, 6, 10, tzinfo=UTC)))

    def test_floor_override_none_only_leaves_the_search_window(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        floor = fetch.resolve_floor("https://x", "v", now=now,
                                    root={"timestamp": "20261206_090000",
                                          "version": "v"}, override="none")
        self.assertLess(floor.when, now - timedelta(hours=40))

    def test_floor_never_goes_below_the_search_window(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        floor = fetch.resolve_floor("https://x", "v", now=now,
                                    root={"timestamp": "20200101_000000",
                                          "version": "v"})
        self.assertGreaterEqual(floor.when, now - timedelta(hours=config.SEARCH_HOURS))

    def test_candidate_selection_prefers_the_newest_above_the_floor(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        cands = [fetch.Candidate(now - timedelta(hours=h), "u", size=1_400_000_000)
                 for h in (2, 3, 4)]
        ch = fetch.choose(cands, fetch.Floor(now - timedelta(hours=24)))
        self.assertEqual(ch.candidate.when, now - timedelta(hours=2))

    def test_size_filter_skips_a_truncated_file_and_retries_without_it(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        good = fetch.Candidate(now - timedelta(hours=5), "a", size=1_400_000_000)
        small = fetch.Candidate(now - timedelta(hours=2), "b", size=40_000_000)
        ch = fetch.choose([small, good], fetch.Floor(now - timedelta(hours=24)),
                          last_size=1_400_000_000)
        self.assertEqual(ch.candidate.url, "a")
        # and with nothing left to fall back on, the small file is still used
        ch2 = fetch.choose([small], fetch.Floor(now - timedelta(hours=24)),
                           last_size=1_400_000_000)
        self.assertEqual(ch2.candidate.url, "b")

    def test_floor_can_rule_out_everything(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        cands = [fetch.Candidate(now - timedelta(hours=h), "u", size=1_400_000_000)
                 for h in (30, 40)]
        ch = fetch.choose(cands, fetch.Floor(now - timedelta(hours=24)))
        self.assertIsNone(ch.candidate)
        self.assertIn("下界", ch.reason)


class TestFloorRobustness(unittest.TestCase):
    """The floor must never be able to freeze the product forever."""

    NOW = datetime(2026, 12, 6, 12, 30, tzinfo=UTC)

    def test_a_future_timestamp_is_clamped_not_obeyed(self):
        """A live root.json dated in the future would otherwise block every
        candidate the search window can produce -- a silent, permanent stop."""
        root = {"timestamp": "20270101_000000", "version": "v"}
        floor = fetch.resolve_floor("https://x", "v", now=self.NOW, root=root)
        # Not obeyed: the floor is pulled back to the current hour, so the
        # pipeline is stalled for a couple of hours rather than for as long as
        # that file stays live.
        self.assertLessEqual(floor.when, self.NOW)
        self.assertEqual(floor.when, self.NOW.replace(minute=0, second=0,
                                                      microsecond=0))
        self.assertFalse(floor.blocks(self.NOW + timedelta(hours=1)))

    def test_the_later_of_the_two_sources_wins(self):
        remote = {"timestamp": "20261206_080000", "version": "v"}
        local = {"timestamp": "20261206_100000", "version": "v"}
        floor = fetch.resolve_floor("https://x", "v", now=self.NOW,
                                    root=remote, local_root=local)
        self.assertEqual(floor.when, datetime(2026, 12, 6, 10, tzinfo=UTC))
        # and the other way round: an older local copy cannot lower the remote
        floor2 = fetch.resolve_floor("https://x", "v", now=self.NOW,
                                     root=local, local_root=remote)
        self.assertEqual(floor2.when, datetime(2026, 12, 6, 10, tzinfo=UTC))

    def test_no_source_at_all_is_a_bootstrap(self):
        floor = fetch.resolve_floor("https://x", "v", now=self.NOW,
                                    root=None, local_root=None)
        self.assertTrue(floor.bootstrap)
        self.assertLess(floor.when, self.NOW - timedelta(hours=40))

    def test_override_disable_is_accepted(self):
        floor = fetch.resolve_floor("https://x", "v", now=self.NOW,
                                    root={"timestamp": "20261206_100000",
                                          "version": "v"}, override="disable")
        self.assertLess(floor.when, self.NOW - timedelta(hours=40))


class TestStability(unittest.TestCase):
    """A file rewritten during the read must not be published."""

    def test_signatures_compare_by_content(self):
        a = ("1400000000", "Sat, 05 Dec 2026 02:00:44 GMT", '"x"')
        self.assertTrue(fetch.stable(a, tuple(a)))
        self.assertFalse(fetch.stable(a, ("1400000001",) + a[1:]))
        self.assertFalse(fetch.stable(None, a))
        self.assertFalse(fetch.stable(a, None))


class TestDiscovery(unittest.TestCase):
    """The walk, exercised without the network.

    The HTML below is the real shape of a day index (captured 2026-12-06): one
    anchor per file, no sizes, and a trailing "N files found".
    """

    PAGE = """<html><body>
<a href='/prod/.../satcorps-gcc.v02b.geoleo.glob-comp.2026340.0000.3km.nc'
   title='Click to view file satcorps-gcc.v02b.geoleo.glob-comp.2026340.0000.3km.nc'>satcorps-gcc.v02b.geoleo.glob-comp.2026340.0000.3km.nc</a><br/>
<a href='/prod/.../satcorps-gcc.v02b.geoleo.glob-comp.2026340.0100.3km.nc'>satcorps-gcc.v02b.geoleo.glob-comp.2026340.0100.3km.nc</a><br/>
<a href='/prod/.../satcorps-gcc.v02b.geoleo.glob-comp.2026339.2300.3km.nc'>satcorps-gcc.v02b.geoleo.glob-comp.2026339.2300.3km.nc</a><br/>
<br/>End of directory listing, 3 files found.<br/>
</body></html>"""

    def test_list_day_parses_the_index_and_keeps_only_this_days_files(self):
        day = datetime(2026, 12, 6, tzinfo=UTC)
        original = fetch.http_get_text
        fetch.http_get_text = lambda url, timeout=0: self.PAGE
        try:
            hours = fetch.list_day(day)
        finally:
            fetch.http_get_text = original
        self.assertEqual(hours, [0, 1])          # 23:00 belongs to day 339

    def test_a_missing_day_is_empty_not_unknown(self):
        original = fetch.http_get_text
        fetch.http_get_text = lambda url, timeout=0: ""
        try:
            self.assertEqual(fetch.list_day(datetime(2026, 12, 6, tzinfo=UTC)), [])
        finally:
            fetch.http_get_text = original

    def test_unreachable_host_stops_after_a_few_probes(self):
        """An outage must not turn into 48 requests: three strikes and out."""
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        calls = {"n": 0}

        def no_index(url, timeout=0):
            return None

        def no_head(url, timeout=0):
            calls["n"] += 1
            return None

        saved = (fetch.http_get_text, fetch.head)
        fetch.http_get_text = no_index
        fetch.head = no_head
        try:
            got = fetch.discover(now=now, search_hours=6, min_age_hours=2)
        finally:
            fetch.http_get_text, fetch.head = saved
        self.assertEqual(got, [])
        self.assertLessEqual(calls["n"], 2)      # one reachability check

    def test_discovery_is_newest_first_and_respects_the_age_window(self):
        now = datetime(2026, 12, 6, 12, tzinfo=UTC)
        saved = (fetch.list_day, fetch.head)
        fetch.list_day = lambda day, timeout=0: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                                 10, 11, 12]
        fetch.head = lambda url, timeout=0: {"size": 1_400_000_000}
        try:
            got = fetch.discover(now=now, search_hours=24, min_age_hours=2)
        finally:
            fetch.list_day, fetch.head = saved
        self.assertTrue(got)
        self.assertEqual(got[0].when, now - timedelta(hours=2))
        self.assertEqual([c.when for c in got], sorted([c.when for c in got],
                                                       reverse=True))
        self.assertTrue(all(c.when <= now - timedelta(hours=2) for c in got))


class TestPublish(unittest.TestCase):
    def _tree(self, d: Path, manifest: dict | None = None) -> Path:
        out = d / "out"
        (out / "L0" / "tau").mkdir(parents=True)
        (out / "L0" / "tau" / "px.webp").write_bytes(b"RIFF\0\0\0\0WEBP")
        data = {"timestamp": "20261206_100000",
                "baseUrl": "https://example.org/polar/",
                "version": "abc123"}
        data.update(manifest or {})
        (out / "root.json").write_text(json.dumps(data), encoding="utf-8")
        return out

    def test_refuses_a_placeholder_base_url(self):
        """Shipping localhost would point every client at a dead host."""
        with tempfile.TemporaryDirectory() as d:
            out = self._tree(Path(d), {"baseUrl": "http://localhost:8080/cloudfield/"})
            with self.assertRaises(publish.PublishError):
                publish.publish(out, dry_run=True, workdir=Path(d) / "w")
            res = publish.publish(out, dry_run=True, workdir=Path(d) / "w",
                                  allow_placeholder=True)
            self.assertFalse(res["pushed"])

    def test_refuses_a_manifest_without_a_timestamp(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._tree(Path(d), {"timestamp": ""})
            with self.assertRaises(publish.PublishError):
                publish.publish(out, dry_run=True, workdir=Path(d) / "w")

    def test_the_site_root_gets_a_default_document(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._tree(Path(d))
            res = publish.publish(out, dry_run=True, workdir=Path(d) / "w")
            idx = Path(res["repo"]) / "index.html"
            self.assertTrue(idx.is_file())
            self.assertIn("20261206_100000", idx.read_text(encoding="utf-8"))

    def test_dry_run_makes_one_orphan_commit(self):
        with tempfile.TemporaryDirectory() as d:
            out = self._tree(Path(d))
            res = publish.publish(out, dry_run=True, workdir=Path(d) / "w",
                                  message="test field")
            repo = Path(res["repo"])
            log = subprocess.run(["git", "log", "--format=%H %s", "-n", "5"],
                                 cwd=repo, capture_output=True, text=True).stdout
            self.assertEqual(len(log.strip().splitlines()), 1)
            self.assertIn("test field", log)
            self.assertFalse(res["pushed"])
            self.assertTrue((repo / ".nojekyll").is_file())
            self.assertTrue((repo / "L0" / "tau" / "px.webp").is_file())

    def test_refuses_a_tree_without_a_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(publish.PublishError):
                publish.publish(Path(d), dry_run=True, workdir=Path(d) / "w")

    def test_token_is_redacted_from_the_remote(self):
        self.assertEqual(
            publish._redact("https://x-access-token:abc@github.com/a/b.git"),
            "https://***@github.com/a/b.git")

    def test_remote_prefers_the_explicit_value(self):
        self.assertEqual(publish.remote_for("git@example.com:x.git"),
                         "git@example.com:x.git")


if __name__ == "__main__":
    unittest.main(verbosity=2)
