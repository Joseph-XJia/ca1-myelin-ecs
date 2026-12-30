"""Fast counterexamples for the rerun. No production data or integrations are generated."""
import sys
import unittest

import numpy as np

from preflight import ROOT, check_geometry, configs, effective
from revcore import pair_cell, protocol
from Section_1.pack_fine_processes import disc_offsets, fill_radius
from Section_2.homog32 import homogenise

sys.path[:0] = [str(ROOT / "figures" / s) for s in ("S2", "S4", "S6")]
from build_rev_csv import cond_values
from _rebaseline_paired_metrics import paired_metrics
from phase_edge_check import filtered_window, PER_MS


class Contract(unittest.TestCase):
    def test_bilateral_static_pairs(self):
        p, i = "pyramidal", "interneuron"
        both = {protocol.S3_POST_MODE: protocol.MATCHED_WRAPS}
        self.assertNotEqual(protocol.output_protocol({}), protocol.output_protocol(both))
        for pre, post, expected in [
            (p, p, list(range(2, 17))), (i, i, list(range(2, 9))),
            (p, i, [2, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8]),
            (i, p, [2, 4, 7, 9, 11, 14, 16]),
        ]:
            levels = range(2, protocol.FULL_WRAPS[pre] + 1)
            self.assertEqual([protocol.static_post_layers(pre, post, n, both) for n in levels], expected)
            self.assertEqual([protocol.static_post_layers(pre, post, n, {}) for n in levels],
                             [protocol.FULL_WRAPS[post]] * len(expected))
        for n in (1, 2.5, 9, 16):
            with self.assertRaises(ValueError):
                protocol.static_post_layers(i, p, n, both)
        with self.assertRaises(ValueError):
            protocol.output_protocol({protocol.S3_POST_MODE: "copy_raw"})
        with self.assertRaises(ValueError):
            effective("changing", "baseline", configs()["changing"], bilateral=True)
        with self.assertRaises(ValueError):
            effective("network", "dynamic", configs()["network"], bilateral=True)

    def test_foreign_swc_and_unapproved_settings(self):
        for name in ("c11471", "c10861", "unknown"):
            with self.assertRaises(ValueError):
                protocol.verify_swc(name + ".CNG.swc")
        for program in ("static", "changing", "network"):
            c = configs()[program]
            if program == "network":
                c["common"]["NIMG_REV_NET_RELEASE_THRESHOLD_MV"] = "-20"
            else:
                c["common"]["NIMG_REV_PAIR_RELEASE_THRESHOLD_MV"] = "-20,0"
            with self.assertRaises(ValueError):
                effective(program, "dynamic" if program == "network" else "baseline", c)
        with self.assertRaisesRegex(ValueError, "Pre-seam-fix"):
            check_geometry(ROOT / "data/extracellular_fraction/gap_20nm", 20, smoke=False)

    def test_seam_and_pixel_area(self):
        # Every candidate on either end of the domain is in the same batch.
        # Vary the final partial bin independently of the seed.
        for length in (89, 97, 107, 123, 130):
            for gap in (4, 7.6):
                for seed in (11, 12, 13):
                    m = np.zeros((length, 173), dtype=bool)
                    m[:, [0, -1]] = True
                    expected = m.sum()
                    rng = np.random.default_rng(seed)
                    for r in (10, 5, 3):
                        n = fill_radius(m, r, gap, rng, 24)
                        expected += n * len(disc_offsets(r)[0])
                        self.assertEqual(m.sum(), expected)

    def test_axes(self):
        # An open corridor along the first index must be permeable in x.
        m = np.zeros((48, 36), bool)
        m[:, ::2] = True
        h = homogenise(m)
        self.assertAlmostEqual(h["M_axis0"], 0.5)
        self.assertAlmostEqual(h["M_axis1"], 0)
        g = dict.fromkeys(("width_cv", "width_p10_nm", "width_p90_nm", "constrictivity", "percolates_x",
                           "percolating_frac", "largest_cc_frac", "n_components", "specific_surface_um_inv"), 1)
        h.update(M_axis1=0.25, T10_ms=1, T50_ms=2, T90_ms=3)
        self.assertEqual(cond_values(h, g)["D_aniso_ratio"], 2)

    def test_first_stimulus_and_crossing(self):
        t = np.arange(211.)
        soma = np.full_like(t, -65.)
        soma[51] = -1
        tip = np.full_like(t, -65.)
        tip[55], tip[150], tip[160] = -2, 32, 44
        c = pair_cell.chain_conduction(t, [soma, tip], [0., 90.], t_from=50, t_to=150,
                                      release_threshold=0., soma_trace=soma)
        self.assertIsNotNone(c["t_cross_soma_ms"])
        self.assertEqual(c["peak_last_node_mV"], -2)
        self.assertIsNone(c["velocity_m_s"])
        self.assertFalse(pair_cell.check_release(c, [150., 160.]))
        with self.assertRaises(RuntimeError):
            pair_cell.check_release(c, [55.])
        tip[55] = 0
        self.assertIsNone(pair_cell.crossing_time(t, tip, 0., 50., 150.))
        tip[55] = 1
        self.assertIsNotNone(pair_cell.crossing_time(t, tip, 0., 50., 150.))

    def test_polarity(self):
        t = np.arange(501.)
        v = np.full_like(t, -69.8)
        self.assertEqual(paired_metrics(t, v, 250, 258, -70, False)["max_amplitude"], 0)
        v[260] = -71.5
        self.assertAlmostEqual(paired_metrics(t, v, 250, 258, -70, False)["max_amplitude"], 1.5)

    def test_no_leakage_across_phases(self):
        raw = np.zeros(600 * PER_MS)
        raw[200*PER_MS-1] = raw[400*PER_MS] = 1000
        np.testing.assert_array_equal(filtered_window(raw, 200, 400), 0.0)

    def test_output_locations_are_injective(self):
        names = configs()["network"]["arms"]
        locations = {protocol.network_location(arm, r) for arm in names for r in range(1, 9)}
        self.assertEqual(len(locations), len(names)*8)


if __name__ == "__main__":
    unittest.main()
