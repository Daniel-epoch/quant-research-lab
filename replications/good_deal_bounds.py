"""One-period good-deal bounds with a traded forward and bid/ask constraints."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize
from scipy.stats import norm


def payoff(states, strike, kind):
    sign = {"call": 1, "put": -1}[kind]
    return np.maximum(sign * (states - strike), 0)


class PricingBounds:
    """Optimize in coordinates x = q/sqrt(p), where q denotes pricing probabilities."""

    def __init__(self, states, physical, forward, discount, quotes):
        self.states = np.asarray(states, dtype=float)
        physical = np.asarray(physical, dtype=float)
        if (self.states.ndim != 1 or self.states.shape != physical.shape or
                len(physical) < 2 or not np.isfinite(self.states).all() or
                np.any(self.states <= 0) or not np.all(np.diff(self.states) > 0) or
                not np.isfinite(physical).all() or np.any(physical <= 0) or
                not np.isclose(physical.sum(), 1, atol=1e-10, rtol=0) or
                not np.isfinite([forward, discount]).all() or forward <= 0 or discount <= 0):
            raise ValueError("Require ordered positive states, positive probabilities summing to one, and positive forward/discount.")
        self.root_p = np.sqrt(physical / physical.sum())
        self.forward = forward
        self.discount = discount
        self.scale = forward * discount
        self.equal = np.vstack([self.root_p, self.root_p * self.states / forward])
        self.quote_matrix, self.bid, self.ask = [], [], []
        for row in quotes.itertuples(index=False):
            if (row.kind not in {"call", "put"} or
                    not np.isfinite([row.strike, row.bid, row.ask]).all() or
                    row.strike <= 0 or not 0 <= row.bid <= row.ask):
                raise ValueError("Require call/put, positive strike, and 0 <= bid <= ask.")
            vector = payoff(self.states, row.strike, row.kind) * self.root_p / forward
            if row.bid == row.ask:
                self.equal = np.vstack([self.equal, vector])
            else:
                self.quote_matrix.append(vector)
                self.bid.append(row.bid / self.scale)
                self.ask.append(row.ask / self.scale)
        exact = quotes.loc[quotes["bid"].eq(quotes["ask"]), "bid"].to_numpy() / self.scale
        self.rhs = np.r_[1., 1., exact]
        self.quote_matrix = np.asarray(self.quote_matrix).reshape(-1, len(self.states))
        self.bid = np.asarray(self.bid)
        self.ask = np.asarray(self.ask)
        feasible = self.linear(np.zeros(len(self.states)))
        if not feasible.success:
            raise ValueError(f"Infeasible state grid or inconsistent quotes: {feasible.message}")
        # Linprog checks the full system first. Remove redundant exact constraints
        # from the quadratic solve, where SLSQP needs independent gradients.
        _, r, pivots = qr(self.equal.T, pivoting=True, mode="economic")
        diagonal = np.abs(np.diag(r))
        tolerance = np.finfo(float).eps * max(self.equal.shape) * diagonal.max()
        keep = np.sort(pivots[:np.count_nonzero(diagonal > tolerance)])
        self.linear_constraints = [LinearConstraint(self.equal[keep], self.rhs[keep], self.rhs[keep])]
        if len(self.bid):
            self.linear_constraints.append(LinearConstraint(self.quote_matrix, self.bid, self.ask))
        self.minimum = self.solve(feasible.x, lambda x: x @ x, lambda x: 2 * x)
        self.floor = np.sqrt(max(0., self.minimum @ self.minimum - 1.))

    def linear(self, objective):
        return linprog(
            objective,
            A_ub=np.vstack([self.quote_matrix, -self.quote_matrix]) if len(self.bid) else None,
            b_ub=np.r_[self.ask, -self.bid] if len(self.bid) else None,
            A_eq=self.equal, b_eq=self.rhs, bounds=(0., None), method="highs",
        )

    def solve(self, start, objective, jacobian, radius_squared=None):
        constraints = list(self.linear_constraints)
        if radius_squared is not None:
            constraints.append({"type": "ineq", "fun": lambda x: radius_squared - x @ x,
                                "jac": lambda x: -2 * x})
        result = minimize(objective, start, jac=jacobian, method="SLSQP",
                          bounds=Bounds(0, np.inf), constraints=constraints,
                          options={"ftol": 1e-11, "maxiter": 500})
        x = result.x
        y = self.quote_matrix @ x
        if (not result.success or not np.isfinite(x).all() or x.min() < -1e-7 or
                np.max(np.abs(self.equal @ x - self.rhs)) > 1e-7 or
                np.any(y < self.bid - 1e-7) or np.any(y > self.ask + 1e-7) or
                (radius_squared is not None and x @ x > radius_squared + 1e-7)):
            raise RuntimeError(f"Constrained optimization failed: {result.message}")
        return x

    def interval(self, strike, kind, sharpe=None):
        v = payoff(self.states, strike, kind) * self.root_p / self.forward
        if sharpe is None:
            prices = []
            for sign in (1., -1.):
                result = self.linear(sign * v)
                if not result.success:
                    raise RuntimeError(result.message)
                prices.append(self.scale * (v @ result.x))
            return tuple(prices)
        if not np.isfinite(sharpe) or sharpe < self.floor - 1e-8:
            raise ValueError(f"Sharpe cap must be at least {self.floor:.6f}.")
        if abs(sharpe - self.floor) <= 1e-8:
            price = self.scale * (v @ self.minimum)
            return price, price
        return tuple(self.scale * (v @ self.solve(
            self.minimum, lambda x: sign * (v @ x), lambda x: sign * v,
            1 + sharpe ** 2,
        )) for sign in (1., -1.))


def demo_inputs():
    # Quantile grid plus explicit low-probability tails. Q comes from a smooth
    # exponential tilt; the same discrete Q generates every quoted option.
    z = norm.ppf((np.arange(79) + 0.5) / 79)
    z = np.r_[-4.5, z, 4.5]
    states = 102 * np.exp(0.19 * z)
    p = np.r_[0.0003, np.full(79, 0.9994 / 79), 0.0003]
    q = p * np.exp(-0.24 * z)
    q /= q.sum()
    discount = .98
    forward = q @ states
    quotes = []
    for strike, kind in [(80, "put"), (95, "put"), (105, "call"), (120, "call")]:
        mid = discount * (q @ payoff(states, strike, kind))
        quotes.append({"strike": strike, "kind": kind, "bid": max(0, mid - .15), "ask": mid + .15})
    return states, p, forward, discount, pd.DataFrame(quotes), q


def run(args):
    if args.quotes is None:
        if any(value is not None for value in (args.states, args.forward, args.discount)):
            raise ValueError("Custom mode requires --quotes, --states, --forward, and --discount.")
        states, p, forward, discount, quotes, reference_q = demo_inputs()
    else:
        if any(value is None for value in (args.states, args.forward, args.discount)):
            raise ValueError("Custom mode requires --quotes, --states, --forward, and --discount.")
        scenarios = pd.read_csv(args.states).sort_values("state")
        states, p = scenarios["state"].to_numpy(), scenarios["probability"].to_numpy()
        forward, discount = args.forward, args.discount
        quotes = pd.read_csv(args.quotes)
        reference_q = None
    model = PricingBounds(states, p, forward, discount, quotes)
    if any(not np.isfinite(cap) or cap < 0 for cap in args.caps):
        raise ValueError("Sharpe caps must be finite and nonnegative.")
    caps = sorted(set(args.caps))
    holdout = {}
    if args.holdout:
        observed = pd.read_csv(args.holdout)
        observed = observed.loc[observed["kind"].eq(args.kind)]
        if observed.empty or observed["strike"].duplicated().any():
            raise ValueError("Holdout needs distinct strikes for the target kind.")
        for row in observed.itertuples(index=False):
            if (not np.isfinite([row.strike, row.bid, row.ask]).all() or
                    row.strike <= 0 or not 0 <= row.bid <= row.ask):
                raise ValueError("Invalid holdout strike or bid/ask.")
            holdout[row.strike] = (row.bid, row.ask)
    strikes = args.strikes or list(holdout) or [forward * ratio for ratio in (.7, .8, .9, 1, 1.1, 1.2, 1.3)]
    if any(not np.isfinite(strike) or strike <= 0 for strike in strikes):
        raise ValueError("Target strikes must be finite and positive.")
    rows = []
    for strike in sorted(set(strikes)):
        observed = quotes["kind"].eq(args.kind) & np.isclose(quotes["strike"], strike)
        if observed.any():
            raise ValueError(f"Target {args.kind} {strike:g} appears among the calibration quotes.")
        reference = (discount * (reference_q @ payoff(states, strike, args.kind))
                     if reference_q is not None else None)
        for cap in [None, *caps]:
            if cap is not None and cap < model.floor - 1e-8:
                lower = upper = np.nan
                status = "below_feasible_floor"
            else:
                lower, upper = model.interval(strike, args.kind, cap)
                status = "feasible"
            bid, ask = holdout.get(strike, (np.nan, np.nan))
            overlap = (upper + 1e-7 >= bid and lower - 1e-7 <= ask
                       if np.isfinite([bid, lower, upper]).all() else None)
            rows.append({"kind": args.kind, "strike": strike,
                         "sharpe_cap": "nonnegative_state_prices" if cap is None else f"{cap:g}",
                         "lower": lower, "upper": upper, "width": upper - lower,
                         "status": status, "synthetic_reference": reference,
                         "holdout_bid": bid, "holdout_ask": ask, "holdout_overlap": overlap})
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "bounds.csv", index=False)
    pd.DataFrame([{"source": "synthetic" if reference_q is not None else "user_input",
                   "forward": forward, "discount": discount, "states": len(states),
                   "calibration_quotes": len(quotes), "minimum_feasible_cap": model.floor
                   }]).to_csv(output / "setup.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.3, 4.8), layout="constrained")
    for cap, frame in table.loc[table["status"].eq("feasible")].groupby("sharpe_cap", sort=False):
        title = "Nonnegative state prices" if cap == "nonnegative_state_prices" else f"Sharpe cap {cap}"
        ax.fill_between(frame["strike"], frame["lower"], frame["upper"], alpha=.19, label=title)
    if reference_q is not None:
        curve = table.drop_duplicates("strike")
        ax.plot(curve["strike"], curve["synthetic_reference"], color="#152d40", lw=1.4, label="Synthetic reference")
    ax.set(xlabel="Strike", ylabel="Discounted price", title=f"Good-deal bounds for held-out {args.kind}s")
    ax.legend()
    fig.savefig(output / "bounds.png", dpi=150)
    plt.close(fig)
    print(f"Minimum feasible horizon Sharpe cap: {model.floor:.6f}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, help="CSV with strike,kind,bid,ask for one expiry")
    parser.add_argument("--holdout", type=Path, help="Out-of-calibration CSV with strike,kind,bid,ask")
    parser.add_argument("--states", type=Path, help="CSV with state,probability for the same expiry")
    parser.add_argument("--forward", type=float)
    parser.add_argument("--discount", type=float)
    parser.add_argument("--kind", choices=["put", "call"], default="put")
    parser.add_argument("--strikes", type=float, nargs="+")
    parser.add_argument("--caps", type=float, nargs="+", default=[.2, .25, .35, .6])
    run(parser.parse_args())
