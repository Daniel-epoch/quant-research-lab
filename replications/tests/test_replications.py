import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equity_ml_walk_forward import features_and_target, rebalance, synthetic_panel, walk_forward
from good_deal_bounds import PricingBounds, demo_inputs, payoff


class GoodDealTest(unittest.TestCase):
    def test_three_states_analytical_bounds(self):
        # For q1 = q3 = a, q2 = 1 - 2a, E[q^2/p] = 1 + 18(a - 1/3)^2.
        quotes = pd.DataFrame(columns=["strike", "kind", "bid", "ask"], dtype=float)
        model = PricingBounds([80, 100, 120], [1/3] * 3, 100, 1, quotes)
        np.testing.assert_allclose(model.interval(100, "put"), [0, 10], atol=1e-7)
        np.testing.assert_allclose(model.interval(100, "put", .2),
                                   20 * (1/3 + np.array([-1, 1]) * .2 / np.sqrt(18)), atol=1e-7)

    def test_redundant_exact_quotes_are_supported(self):
        quotes = pd.DataFrame({"strike": [100, 100], "kind": ["put", "put"],
                               "bid": [5, 5], "ask": [5, 5]})
        model = PricingBounds([80, 100, 120], [1/3] * 3, 100, 1, quotes)
        np.testing.assert_allclose(model.interval(100, "put", .5), [5, 5], atol=1e-7)
        quotes.loc[1, ["bid", "ask"]] = 6
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            PricingBounds([80, 100, 120], [1/3] * 3, 100, 1, quotes)

    def test_synthetic_reference_and_nested_intervals(self):
        states, p, forward, discount, quotes, q = demo_inputs()
        model = PricingBounds(states, p, forward, discount, quotes)
        with self.assertRaises(ValueError):
            model.interval(90, "put", .2)
        book = [model.interval(90, "put", cap) for cap in (.25, .35, .6, None)]
        self.assertTrue(np.all(np.diff(np.asarray(book)[:, 0]) <= 1e-7))
        self.assertTrue(np.all(np.diff(np.asarray(book)[:, 1]) >= -1e-7))
        lower, upper = book[0]
        self.assertLess(lower, discount * (q @ payoff(states, 90, "put")))
        self.assertGreater(upper, discount * (q @ payoff(states, 90, "put")))


class EquityTest(unittest.TestCase):
    def test_cash_and_frozen_position(self):
        held = np.array([.3, .4, 0.])
        cash = .3
        revised, residual, turnover, fees = rebalance(
            held, cash, np.array([False, False, True]), np.array([True, False, True]), .001, .002)
        self.assertEqual(revised[1], held[1])
        self.assertEqual(revised[0], 0)
        self.assertAlmostEqual(revised.sum() + residual + fees, 1)
        self.assertAlmostEqual(turnover, held[0] + revised[2])
        self.assertAlmostEqual(fees, .002 * held[0] + .001 * revised[2])

    def test_changing_future_input_does_not_change_earlier_scores_or_trades(self):
        panel = tuple(part.iloc[:47].copy() for part in synthetic_panel())
        future = tuple(part.copy() for part in panel)
        for part in future[1:]:
            part.iloc[43:, :80] *= 1.4
        features, _ = features_and_target(panel[1], panel[2], panel[3], panel[4])
        revised, _ = features_and_target(future[1], future[2], future[3], future[4])
        np.testing.assert_array_equal(features[:43], revised[:43])
        model_a, train_a = walk_forward(panel, "2014-01")
        model_b, train_b = walk_forward(future, "2014-01")
        pd.testing.assert_frame_equal(model_a.iloc[:20], model_b.iloc[:20])
        pd.testing.assert_frame_equal(train_a.iloc[:1], train_b.iloc[:1])
        self.assertTrue((train_a["last_label_exit_date"].dt.to_period("M")
                         <= pd.PeriodIndex(train_a["signal_month"], freq="M")).all())


if __name__ == "__main__":
    unittest.main()
