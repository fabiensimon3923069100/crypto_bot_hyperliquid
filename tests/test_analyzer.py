import unittest

from analyze import sum_depth_within_bps, best_bid_ask, clamp


class TestAnalyzer(unittest.TestCase):
    def test_best_bid_ask(self):
        levels = [
            [{"px": 100, "sz": 1}, {"px": 99, "sz": 2}],
            [{"px": 101, "sz": 1.5}, {"px": 102, "sz": 2}],
        ]
        bid, ask = best_bid_ask(levels)
        self.assertEqual(bid, 100)
        self.assertEqual(ask, 101)

    def test_depth_within_bps(self):
        levels = [
            {"px": 100, "sz": 1},
            {"px": 99.9, "sz": 2},
            {"px": 99.0, "sz": 3},
        ]
        total = sum_depth_within_bps(levels, 100, 10, True)
        self.assertAlmostEqual(total, 3)

    def test_clamp(self):
        self.assertEqual(clamp(5, 0, 10), 5)
        self.assertEqual(clamp(-1, 0, 10), 0)
        self.assertEqual(clamp(11, 0, 10), 10)


if __name__ == "__main__":
    unittest.main()
