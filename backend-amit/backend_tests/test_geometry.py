"""Unit tests for the pure-Python polygon pre-check (no GIS libraries)."""
import unittest

from services import geometry_service as gs

# ~164 m x 144 m (~2.4 ha) field near Needamangalam: geospatial-snehendu/examples/sample_request.json
SAMPLE = [[[79.4200, 10.7800], [79.4215, 10.7800], [79.4215, 10.7813],
           [79.4200, 10.7813], [79.4200, 10.7800]]]


def square(lon, lat, side_deg):
    return [[[lon, lat], [lon + side_deg, lat], [lon + side_deg, lat + side_deg],
             [lon, lat + side_deg], [lon, lat]]]


class TestValidatePolygon(unittest.TestCase):
    def test_sample_field_is_valid(self):
        self.assertEqual(gs.validate_polygon(SAMPLE), [])
        self.assertAlmostEqual(gs.area_ha(SAMPLE), 2.37, delta=0.05)

    def test_clockwise_ring_is_valid(self):
        ring = list(reversed(SAMPLE[0]))
        self.assertEqual(gs.validate_polygon([ring]), [])

    def test_below_minimum_area_rejected(self):
        tiny = square(79.42, 10.78, 0.0001)   # ~11 m x 11 m = ~0.012 ha
        problems = gs.validate_polygon(tiny)
        self.assertEqual(len(problems), 1)
        self.assertIn("too small", problems[0])
        self.assertIn("0.05 ha", problems[0])

    def test_just_above_minimum_area_accepted(self):
        field = square(79.42, 10.78, 0.00025)   # ~27 m x 27 m = ~0.075 ha
        self.assertEqual(gs.validate_polygon(field), [])

    def test_above_maximum_area_rejected_with_original_message(self):
        big = square(79.0, 12.0, 1.0)
        problems = gs.validate_polygon(big)
        self.assertEqual(len(problems), 1)
        self.assertIn("too large", problems[0])
        self.assertIn("maximum is 5.0 km2", problems[0])

    def test_bowtie_rejected(self):
        bowtie = [[[79.42, 10.78], [79.4215, 10.7813], [79.4215, 10.78], [79.42, 10.7813], [79.42, 10.78]]]
        self.assertIn("crosses or touches itself", gs.validate_polygon(bowtie)[0])

    def test_ring_touching_itself_at_a_vertex_rejected(self):
        # figure-of-eight sharing the vertex (79.421, 10.781)
        ring = [[79.420, 10.780], [79.421, 10.781], [79.422, 10.780], [79.422, 10.782],
                [79.421, 10.781], [79.420, 10.782], [79.420, 10.780]]
        self.assertIn("crosses or touches itself", gs.validate_polygon([ring])[0])

    def test_spike_folding_back_rejected(self):
        ring = [[79.420, 10.780], [79.422, 10.780], [79.422, 10.782], [79.422, 10.781],
                [79.420, 10.782], [79.420, 10.780]]
        self.assertIn("crosses or touches itself", gs.validate_polygon([ring])[0])

    def test_consecutive_duplicate_points_tolerated(self):
        ring = [SAMPLE[0][0], SAMPLE[0][1], SAMPLE[0][1], SAMPLE[0][2], SAMPLE[0][3], SAMPLE[0][4]]
        self.assertEqual(gs.validate_polygon([ring]), [])

    def test_collinear_extra_vertex_on_edge_is_valid(self):
        ring = [[79.4200, 10.7800], [79.4207, 10.7800], [79.4215, 10.7800], [79.4215, 10.7813],
                [79.4200, 10.7813], [79.4200, 10.7800]]
        self.assertEqual(gs.validate_polygon([ring]), [])

    def test_degenerate_line_rejected(self):
        ring = [[79.42, 10.78], [79.43, 10.78], [79.42, 10.78], [79.42, 10.78]]
        self.assertTrue(gs.validate_polygon([ring]))

    def test_too_few_distinct_points_rejected(self):
        ring = [[79.42, 10.78], [79.43, 10.78], [79.43, 10.78], [79.42, 10.78]]
        self.assertIn("3 distinct", gs.validate_polygon([ring])[0])

    def test_hole_rejected(self):
        self.assertIn("holes", gs.validate_polygon(SAMPLE + SAMPLE)[0])

    def test_too_many_vertices_rejected(self):
        ring = [[79.42 + i * 1e-7, 10.78] for i in range(gs.MAX_VERTICES)] + [[79.42, 10.78]]
        self.assertIn("maximum is", gs.validate_polygon([ring])[0])

    def test_non_finite_and_out_of_range(self):
        self.assertIn("finite", gs.validate_polygon([[[float("nan"), 1], [1, 1], [1, 2], [float("nan"), 1]]])[0])
        out = [[[190, 10], [191, 10], [191, 11], [190, 10]]]
        self.assertIn("outside valid", gs.validate_polygon(out)[0])

    def test_centroid(self):
        lat, lon = gs.polygon_centroid(SAMPLE)
        self.assertAlmostEqual(lat, 10.78065, places=5)
        self.assertAlmostEqual(lon, 79.42075, places=5)


if __name__ == "__main__":
    unittest.main()
