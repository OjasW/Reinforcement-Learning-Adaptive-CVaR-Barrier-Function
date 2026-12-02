"""[DIAG] Does the CBF slack-QP solver (solver/jax_qpth) return the true optimum? No checkpoint needed.

Draws random but realistic unicycle CBF-QPs (top-k humans around the robot, learned kappa range, nominal
actions across the whole box), solves them with model/jax_cbf_qp.solve_slack_qp exactly as the model does,
and compares with an exact reference: with the slack eliminated (s_i = max(0, g_i u - h_i)) the QP is a
strictly convex 2-variable problem with box bounds, which scipy L-BFGS-B solves to ~1e-9.

Runs the model's QP twice: with the [QPFIX] row scaling off (hparams.qp_row_scale=False, the old solver) and
on (the default). Row scaling divides every CBF row, including its slack entry, by c_i = max(1, |h_i|, ||g_i||):
same feasible set, same optimum, better conditioned for the interior-point method.

    python scripts/check_qp_solver.py                       # 2000 random QPs, config defaults
    python scripts/check_qp_solver.py --n 5000 --max-iter 40 --not-improved 3
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_ENABLE_X64", "true")  # same as the trainer: the QP runs in float64
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402


def random_qp_inputs(rng, n, k, eps):
    """qp_obs (n, 6 + 6k), nominal_xy (n, 2), kappa (n, k), r_safe (n, k) in the model's layout."""
    theta = rng.uniform(-np.pi, np.pi, n)
    robot = np.zeros((n, 6))
    robot[:, 0:2] = rng.uniform(-8, 8, (n, 2))       # robot - goal (unused by the QP)
    robot[:, 4] = theta
    robot[:, 5] = 0.3
    dist = rng.uniform(0.55, 8.0, (n, k))             # centre distance, from touching (0.7) to far
    dist[:, 0] = rng.uniform(0.6, 2.0, n)             # nearest human often close
    ang = rng.uniform(-np.pi, np.pi, (n, k))
    rel = np.stack([dist * np.cos(ang), dist * np.sin(ang)], axis=2)        # robot - human
    speed = rng.uniform(0.0, 1.5, (n, k))
    vang = rng.uniform(-np.pi, np.pi, (n, k))
    vel = np.stack([speed * np.cos(vang), speed * np.sin(vang)], axis=2)
    mask = (rng.uniform(size=(n, k)) > 0.1).astype(float)
    mask[:, 0] = 1.0
    blocks = np.concatenate([rel, vel, np.full((n, k, 1), 0.4), mask[..., None]], axis=2)
    qp_obs = np.concatenate([robot, blocks.reshape(n, -1)], axis=1)
    # nominal: body-frame lookahead velocity, forward part across +-v_max (sometimes beyond), lateral eps*omega
    v_nom = rng.uniform(-1.0, 2.0, n)
    w_nom = rng.uniform(-2.0, 2.0, n)
    small = rng.uniform(size=n) < 0.3  # 30% small commands (slowing down, near the goal)
    v_nom = np.where(small, rng.uniform(-0.15, 0.15, n), v_nom)
    w_nom = np.where(small, rng.uniform(-0.2, 0.2, n), w_nom)
    body = np.stack([v_nom, eps * w_nom], axis=1)
    c, s = np.cos(theta), np.sin(theta)
    nominal_xy = np.stack([c * body[:, 0] - s * body[:, 1], s * body[:, 0] + c * body[:, 1]], axis=1)
    kappa = rng.uniform(0.5, 5.0, (n, k))
    r_safe = np.full((n, k), 0.3 + 0.4 + 0.05)
    return qp_obs, nominal_xy, kappa, r_safe


def v_nom_of(nominal_xy, qp_obs):
    th = qp_obs[:, 4]
    return np.cos(th) * nominal_xy[:, 0] + np.sin(th) * nominal_xy[:, 1]


def w_nom_of(nominal_xy, qp_obs, eps):
    th = qp_obs[:, 4]
    return (-np.sin(th) * nominal_xy[:, 0] + np.cos(th) * nominal_xy[:, 1]) / eps


def full_qp(hp, q, p, g, h, low, high):
    """Same matrices as jax_cbf_qp._solve_slack_qp (numpy, batched)."""
    n, k = h.shape
    a = hp.act_dim
    Q = np.zeros((n, a + k, a + k))
    Q[:, :a, :a] = q
    Q[:, a:, a:] = 2.0 * hp.qp_slack_weight * np.eye(k)
    P = np.concatenate([p, np.zeros((n, k))], axis=1)
    eye_k = np.broadcast_to(np.eye(k), (n, k, k))
    zeros_ka = np.zeros((n, k, a))
    box = np.concatenate([np.eye(a), np.zeros((a, k))], axis=1)
    G = np.concatenate([
        np.concatenate([g, -eye_k], axis=2),
        np.concatenate([zeros_ka, -eye_k], axis=2),
        np.broadcast_to(box, (n, a, a + k)),
        np.broadcast_to(-box, (n, a, a + k)),
    ], axis=1)
    H = np.concatenate([h, np.zeros((n, k)), np.broadcast_to(high, (n, a)), np.broadcast_to(-low, (n, a))], axis=1)
    return Q, P, G, H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--k", type=int, default=5, help="QP rows (qp_obs_top_k)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--not-improved", type=int, default=3)
    ap.add_argument("--slack-weight", type=float, default=10.0)
    ap.add_argument("--lookahead", type=float, default=0.2)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp

    from diagnose_qp import reference_solve
    from model import jax_cbf_qp
    from solver.jax_qpth import QPFunction

    assert jax.config.jax_enable_x64, "x64 must be on, like the trainer"
    hp = SimpleNamespace(
        act_dim=2, robot_type="unicycle", lookahead_distance=args.lookahead,
        qp_eps=1e-12, qp_verbose=-1, qp_not_improved_lim=args.not_improved, qp_max_iter=args.max_iter,
        qp_check_q_spd=False, qp_slack_weight=args.slack_weight, qp_row_scale=True,
    )
    hp_old = SimpleNamespace(**{**vars(hp), "qp_row_scale": False})
    low = np.array([-1.5, -1.57])
    high = -low
    params = {"action_low": jnp.asarray(low, jnp.float32), "action_high": jnp.asarray(high, jnp.float32)}

    rng = np.random.default_rng(args.seed)
    qp_obs, nominal_xy, kappa, r_safe = random_qp_inputs(rng, args.n, args.k, args.lookahead)
    qp_obs_j, nom_j = jnp.asarray(qp_obs), jnp.asarray(nominal_xy)
    kap_j, rs_j = jnp.asarray(kappa), jnp.asarray(r_safe)

    # 1) the model's own call, one QP per call (batch 1, as in the rollout and eval), fix off and on
    def model_solver(h_):
        return jax.jit(jax.vmap(lambda o, n_, k_, r_: jax_cbf_qp.solve_slack_qp(
            params, h_, o[None], n_[None], k_[None], r_[None])[0][0]))

    u_old = np.asarray(model_solver(hp_old)(qp_obs_j, nom_j, kap_j, rs_j))
    u_new = np.asarray(model_solver(hp)(qp_obs_j, nom_j, kap_j, rs_j))

    # 2) same QP matrices, for the reference and the row-scaled variant
    q, p = jax.vmap(lambda o, n_: jax_cbf_qp._unicycle_qp_objective(hp, o[None], n_[None]))(qp_obs_j, nom_j)
    g, h, mask = jax.vmap(lambda o, k_, r_: jax_cbf_qp.cbf_constraints(hp, o[None], k_[None], r_[None]))(
        qp_obs_j, kap_j, rs_j)
    q, p, g, h = (np.asarray(x)[:, 0] for x in (q, p, g, h))
    # same matrices rebuilt independently (sanity check that the old model call is the plain QP)
    Q, P, G, H = full_qp(hp, q, p, g, h, low, high)
    e0 = jnp.empty((0,), jnp.float64)
    qpth = jax.jit(jax.vmap(lambda a, b, c, d: QPFunction(
        eps=hp.qp_eps, verbose=-1, notImprovedLim=hp.qp_not_improved_lim, maxIter=hp.qp_max_iter,
        check_Q_spd=False)(a[None], b[None], c[None], d[None], e0, e0)[0]))
    u_mirror = np.asarray(qpth(*(jnp.asarray(x) for x in (Q, P, G, H))))[:, :2]

    u_ref = np.zeros((args.n, 2))
    for i in range(args.n):
        u_ref[i], _ = reference_solve(q[i], p[i], g[i], h[i], hp.qp_slack_weight, low, high,
                                      (u_old[i], np.clip(u_new[i], low, high), np.zeros(2)))

    def report(name, u):
        err = np.linalg.norm(u - u_ref, axis=1)
        bad = err > 1e-2
        rev = bad & (u[:, 0] < -0.05) & (u_ref[:, 0] >= -0.05)
        print(f"{name:34s} wrong (>1e-2): {bad.sum():5d}/{args.n} ({100 * bad.mean():5.2f}%)   "
              f"max err {err.max():.2e}   wrong AND spurious reverse: {rev.sum()}")
        return bad

    print(f"{args.n} random CBF-QPs, k={args.k}, maxIter={args.max_iter}, notImprovedLim={args.not_improved}")
    print(f"old model call vs same matrices rebuilt here: max diff {np.abs(u_old - u_mirror).max():.1e} (should be ~0)")
    bad = report("old solver (qp_row_scale=False)", u_old)
    bad_new = report("fixed solver ([QPFIX], default)", u_new)

    # where do the failures happen?
    u_box = np.clip(np.stack([v_nom_of(nominal_xy, qp_obs), w_nom_of(nominal_xy, qp_obs, args.lookahead)], 1), low, high)
    size = np.abs(u_box[:, 0]) + np.abs(u_box[:, 1]) / 1.57
    for lo_, hi_ in ((0, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, np.inf)):
        sel = (size >= lo_) & (size < hi_)
        if sel.any():
            print(f"   policy action size |v|/1 + |w|/1.57 in [{lo_}, {hi_}): {sel.sum():5d} QPs, "
                  f"wrong: old {100 * bad[sel].mean():5.1f}%  fixed {100 * bad_new[sel].mean():5.1f}%")
    h_max = np.max(np.abs(h), axis=1)
    for lo_, hi_ in ((0, 5), (5, 20), (20, 50), (50, np.inf)):
        sel = (h_max >= lo_) & (h_max < hi_)
        if sel.any():
            print(f"   max |h_qp| in [{lo_:>3}, {hi_:>4}): {sel.sum():5d} QPs, "
                  f"wrong: old {100 * bad[sel].mean():5.1f}%  fixed {100 * bad_new[sel].mean():5.1f}%")


if __name__ == "__main__":
    main()