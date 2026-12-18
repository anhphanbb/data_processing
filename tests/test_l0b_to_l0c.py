"""Small regression tests for the newl0b.f90 port."""
import unittest
import numpy as np
from l0b_to_l0c import background, correct, repair


class TestL0C(unittest.TestCase):
    def test_diagonal_repair(self):
        r = np.arange(9, dtype="f4").reshape(1, 3, 3)
        noise = np.ones((3, 3), "f4")
        noise[1, 1] = 0
        noise[0, 2] = np.nan
        repair(r, noise)
        self.assertEqual(r[0, 1, 1], 7.)  # exclude zero and the bad corner
        self.assertEqual(r.view("u4")[0, 0, 2], 0xffc00000)

    def test_mapping(self):
        b = np.array([[[3, -1, -2]], [[6, 101, 9]]], "f4")
        idx = np.array([[0, 0, -5], [1, 0, 0], [2, 0, 0], [0, 0, 5]], "i4")
        w = np.array([1, 1, 1, 2], "f4")
        self.assertEqual(background(b, 0, idx, w), 15/4)
        self.assertEqual(background(b, 1, idx, w), 24/4)
        self.assertEqual(background(b, 0, idx, w*0), np.float32(np.sqrt(np.float32(np.pi))))
        b[0, 0, 0] = np.nan
        self.assertEqual(background(b, 0, idx, w), 0.)

    def test_nadir_and_invalid_latitude(self):
        r = np.ones((1, 1, 2), "f4")
        lat = np.array([[[45., np.nan]]], "f4")
        correct(r, lat, np.zeros_like(r), np.array([[45., 0., 420.]]),
                r, np.zeros((1, 1, 1, 3), "i4"), np.zeros((1, 1, 1), "f4"), 0., 85.)
        np.testing.assert_array_equal(r, [[[1., 0.]]])

    def test_viewing_angle_rounding(self):
        from l0b_to_l0c import precise_cosine

        # Orbit 00001 P14. A binary32 midpoint distinguishes math libraries.
        iss = [50.11823654174805, -62.09481430053711, 424.27117919921875]
        c = precise_cosine(iss, 50.30493927001953, -63.85136032104492, 85.)
        self.assertEqual(np.float32(8.499664698135852) * c, np.float32(7.9540443))
