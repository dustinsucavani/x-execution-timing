import itertools

import numpy as np
import pytest

from xexec import dp


def evaluate_table(chain, stop, N, s0):
    """Exact expected value of an arbitrary stop table by forward recursion."""
    S = chain.n_states
    dist = np.zeros(S)
    dist[s0] = 1.0
    acc = 0.0  # accumulated expected drift while continuing
    val = 0.0
    for n in range(N + 1):
        st = stop[n] if n < N else np.ones(S, bool)
        val += dist[st] @ chain.GL[st]
        cont = dist * ~st
        acc_add = cont @ chain.Gd
        val += acc_add
        dist = cont @ chain.p
    return val


def test_closed_form_absorbing_two_state():
    # state 1 absorbing with gain a; state 0 gain 0, jumps to 1 w.p. q; no drift
    a, q, N = 2.0, 0.3, 7
    ch = dp.Chain(p=np.array([[1 - q, q], [0.0, 1.0]]), Gd=np.zeros(2), GL=np.array([0.0, a]),
                  counts=np.ones(2))
    V, stop = dp.solve(ch, N)
    for n in range(N + 1):
        assert V[n, 0] == pytest.approx(a * (1 - (1 - q) ** (N - n)))
        assert V[n, 1] == pytest.approx(a)
    assert stop[:, 1].all()
    assert not stop[:N, 0].any()


def test_closed_form_N1():
    p = np.array([[0.6, 0.4], [0.2, 0.8]])
    Gd = np.array([-0.1, 0.05])
    GL = np.array([-0.3, 0.2])
    ch = dp.Chain(p=p, Gd=Gd, GL=GL, counts=np.ones(2))
    V, stop = dp.solve(ch, 1)
    C0 = Gd + p @ GL
    assert np.allclose(V[0], np.maximum(GL, C0))
    assert np.array_equal(stop[0], GL >= C0)


def test_martingale_null_gives_zero():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=4)
    ch = dp.Chain(p=p, Gd=np.zeros(4), GL=np.zeros(4), counts=np.ones(4))
    V, stop = dp.solve(ch, 20)
    assert np.allclose(V, 0.0)
    assert stop.all()  # ties stop


@pytest.mark.parametrize("seed", range(6))
def test_dp_matches_bruteforce_over_all_stop_tables(seed):
    rng = np.random.default_rng(seed)
    S, N = 3, 3
    p = rng.dirichlet(np.ones(S), size=S)
    ch = dp.Chain(p=p, Gd=rng.normal(0, 0.3, S), GL=rng.normal(0, 0.5, S), counts=np.ones(S))
    V, stop = dp.solve(ch, N)
    for s0 in range(S):
        best = -np.inf
        for bits in itertools.product([False, True], repeat=N * S):
            tab = np.array(bits, bool).reshape(N, S)
            tab = np.vstack([tab, np.ones(S, bool)])
            best = max(best, evaluate_table(ch, tab, N, s0))
        assert V[0, s0] == pytest.approx(best, abs=1e-12)
        assert evaluate_table(ch, stop, N, s0) == pytest.approx(V[0, s0], abs=1e-12)


def test_value_monotone_in_horizon():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(5), size=5)
    ch = dp.Chain(p=p, Gd=rng.normal(0, 0.2, 5), GL=rng.normal(0, 0.4, 5), counts=np.ones(5))
    V, _ = dp.solve(ch, 30)
    # more remaining steps -> weakly higher value: V[n] >= V[n+1]
    assert np.all(V[:-1] >= V[1:] - 1e-12)


def test_threshold_structure_under_monotone_kernel():
    # sell side: drift of the bid increasing in imbalance; birth-death kernel is stochastically monotone
    from xexec.synthetic import default_kernel
    K = 8
    P = default_kernel(K, 0.85)
    mu = np.linspace(-0.4, 0.4, K)
    ch = dp.Chain(p=P, Gd=mu, GL=mu, counts=np.ones(K))
    _, stop = dp.solve(ch, 50)
    assert all(dp.threshold_form(stop[n], "sell") for n in range(51))
    ch_b = dp.Chain(p=P, Gd=-mu, GL=-mu, counts=np.ones(K))
    _, stop_b = dp.solve(ch_b, 50)
    assert all(dp.threshold_form(stop_b[n], "buy") for n in range(51))


def test_threshold_form_helper():
    assert dp.threshold_form(np.array([1, 1, 0, 0], bool), "sell")
    assert not dp.threshold_form(np.array([1, 0, 1, 0], bool), "sell")
    assert dp.threshold_form(np.array([0, 0, 1, 1], bool), "buy")
    assert not dp.threshold_form(np.array([1, 1, 0, 0], bool), "buy")
    assert dp.threshold_form(np.zeros(4, bool), "sell") and dp.threshold_form(np.ones(4, bool), "buy")


def test_estimate_chain_recovers_truth():
    rng = np.random.default_rng(7)
    K, n = 4, 400_000
    P = rng.dirichlet(np.ones(K) * 2, size=K)
    mu = np.array([-0.3, -0.1, 0.1, 0.3])
    s = np.empty(n, int)
    s[0] = 0
    cum = P.cumsum(1)
    u = rng.random(n)
    for k in range(1, n):
        s[k] = min(np.searchsorted(cum[s[k - 1]], u[k], side="right"), K - 1)
    step = (rng.random(n) < 0.5 + mu[s] / 2) * 2 - 1  # E[step|s] = mu
    x = np.concatenate([[0], np.cumsum(step[:-1])])
    xL = np.concatenate([x[1:], [x[-1]]])
    mask = np.ones(n, bool)
    mask[-1] = False
    ch = dp.estimate_chain(s, x, xL, mask, K)
    assert np.allclose(ch.p, P, atol=0.01)
    assert np.allclose(ch.Gd, mu, atol=0.02)
    assert np.allclose(ch.GL, mu, atol=0.02)


def test_estimate_chain_respects_mask_and_unseen_state():
    s = np.array([0, 0, 1, 1, 0, 0])
    x = np.array([0, 1, 2, 3, 100, 101])
    mask = np.array([1, 1, 1, 1, 0, 1], bool)
    ch = dp.estimate_chain(s, x, x, mask, 3)
    # the 3->100 jump touches a masked point and must not enter Gd
    assert ch.Gd[1] == pytest.approx(1.0)
    assert ch.p[2, 2] == 1.0 and ch.Gd[2] == 0.0


def test_discretise_edges():
    edges = dp.decile_edges(np.arange(100) / 100)
    assert len(edges) == 9
    st = dp.discretise(np.array([0.0, 0.095, 0.5, 0.99]), edges)
    assert st.min() == 0 and st.max() == 9
    # mass point merges duplicate edges
    x = np.concatenate([np.full(80, 0.5), np.linspace(0, 1, 20)])
    assert len(dp.decile_edges(x)) < 9
