import numpy as np

from xexec.ticks import infer_tick, tick_report, to_ticks


def test_modal_tick_ignores_rare_off_grid_quote():
    bid = np.round(np.arange(30000.0, 30100.0, 0.1), 1)
    ask = bid + 0.1
    ask[17] = bid[17] + 0.04  # one off-grid ask
    assert infer_tick(bid, ask) == 0.1
    r = tick_report(bid, ask, 0.1)
    assert r["min_positive_spread"] == 0.04
    assert r["n_off_grid_ask"] == 1 and r["n_off_grid_bid"] == 0 and r["matches_ref"]


def test_large_tick_inference_and_conversion():
    bid = np.array([0.07479, 0.07480, 0.07478])
    ask = bid + 0.00001
    assert infer_tick(bid, ask) == 1e-5
    t, off = to_ticks(bid, 1e-5)
    assert list(t) == [7479, 7480, 7478] and off == 0


def test_tick_change_is_visible():
    a = infer_tick(np.array([1.0000, 1.0001]), np.array([1.0001, 1.0002]))
    b = infer_tick(np.array([1.000, 1.001]), np.array([1.001, 1.002]))
    assert a == 1e-4 and b == 1e-3 and a != b
