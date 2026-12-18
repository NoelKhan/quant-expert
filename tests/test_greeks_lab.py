"""Module 09: every Greek against a finite difference of the BS price.

Conventions (as documented in greeks.py): vega and rho per 1% move,
theta per calendar day, every other Greek in raw units per year, and
time Greeks are d/dt (calendar time), i.e. minus the d/dT derivative.
"""

import pytest

from greeks import calculate_greeks, portfolio_greeks
from quant_core import BlackScholes

BASE = dict(S=100.0, K=95.0, r=0.03, sigma=0.25, T=0.5, q=0.01)


def price(is_call, S, K, r, sigma, T, q):
    bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
    return bs.call_price() if is_call else bs.put_price()


def g(is_call, **kw):
    return calculate_greeks(**dict(BASE, **kw), is_call=is_call)


def fd(fn, field, h, is_call):
    up = fn(is_call, **{field: BASE[field] + h})
    dn = fn(is_call, **{field: BASE[field] - h})
    return (up - dn) / (2 * h)


def p(is_call, **kw):
    return price(is_call, **dict(BASE, **kw))


@pytest.mark.parametrize("is_call", [True, False])
def test_first_order(is_call):
    gr = g(is_call)
    assert gr.delta == pytest.approx(fd(p, "S", 1e-3, is_call), rel=1e-6)
    assert gr.gamma == pytest.approx(fd(lambda c, **k: g(c, **k).delta, "S", 1e-3, is_call), rel=1e-6)
    assert gr.vega == pytest.approx(fd(p, "sigma", 1e-5, is_call) / 100, rel=1e-6)
    assert gr.rho == pytest.approx(fd(p, "r", 1e-6, is_call) / 100, rel=1e-5)
    assert gr.theta == pytest.approx(-fd(p, "T", 1e-6, is_call) / 365, rel=1e-5)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize(
    "name, of, field, sign",
    [
        ("vanna", "delta", "sigma", 1),
        ("volga", "vega_raw", "sigma", 1),
        ("charm", "delta", "T", -1),
        ("veta", "vega_raw", "T", -1),
        ("speed", "gamma", "S", 1),
        ("zomma", "gamma", "sigma", 1),
        ("color", "gamma", "T", -1),
        ("ultima", "volga", "sigma", 1),
    ],
)
def test_higher_order(is_call, name, of, field, sign):
    def base_greek(c, **kw):
        gr = g(c, **kw)
        return gr.vega * 100 if of == "vega_raw" else getattr(gr, of)

    expected = sign * fd(base_greek, field, 1e-5, is_call)
    assert getattr(g(is_call), name) == pytest.approx(expected, rel=1e-4, abs=1e-8)


def test_put_call_delta_relation():
    # call delta - put delta = exp(-qT)
    import math

    assert g(True).delta - g(False).delta == pytest.approx(math.exp(-0.01 * 0.5))


def test_portfolio_greeks_add_up():
    pos = [
        dict(quantity=2, K=100, T=0.5, sigma=0.2, is_call=True),
        dict(quantity=-1, K=100, T=0.5, sigma=0.2, is_call=False),
    ]
    book = portfolio_greeks(pos, S=100, r=0.03)
    c = calculate_greeks(100, 100, 0.03, 0.2, 0.5, True)
    pt = calculate_greeks(100, 100, 0.03, 0.2, 0.5, False)
    assert book["delta"] == pytest.approx(2 * c.delta - pt.delta)
    assert book["gamma"] == pytest.approx(c.gamma)  # 2 gamma - 1 gamma
