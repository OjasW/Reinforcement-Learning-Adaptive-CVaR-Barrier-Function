"""[DIAG] Is the stop-and-go (or a collision) caused by the policy or by the CBF-QP safety layer?

For every step this script logs the action at each stage of the pipeline, in the same units (m/s, rad/s):

    CNN/GNN/MLP -> nominal_xy (lookahead-point velocity, world frame)
        u_nom  = unconstrained QP optimum = J^-1 nominal_xy      (what the network asked for, unbounded)
        u_box  = u_nom clipped to the action box                 (= the QP with NO CBF rows, see note)
        u_qp   = QP solution with the CBF rows                   (what the safety layer returned)
        a_exec = action_low/high squash of u_qp                  (what step_env received, = eval.py)

  note: the unicycle QP cost is ||J u - nominal_xy||^2 with J^T J = diag(1, eps^2), so without CBF rows the
  problem splits per axis and the box-only solution is exactly clip(u_nom). Same for the single integrator.

So, step by step:
    a_box  vs a_exec   -> what the CBF rows changed (a_box = squash(u_box), the policy without the safety layer)
    u_qp   vs a_exec   -> what the tanh squash after the QP changed (the CBF guarantee is on u_qp, not a_exec)

It also logs, per QP row: kappa (or beta), R_safe, h = ||d_lookahead||^2 - R^2, slack, and the CBF residual
G u - h_qp for u_box, u_qp and a_exec (> 0 means that action breaks the row).

Solver check (on by default, --no-check-solver to skip): every step where the CBF rows matter is re-solved with
an exact reference (slack eliminated -> strictly convex 2-variable problem with box bounds -> scipy L-BFGS-B).
A step counts as a solver error if
    - the QP changed an action that already satisfied every row (then u_box is provably THE optimum), or
    - u_qp is > 1e-2 away from the reference optimum and has a higher QP cost.
So every QP-made reversal is split into "the CBF needed it" and "the solver got it wrong".

Attribution of each reversing step (executed v < -0.05):
    reverse_policy         the policy alone already reverses (a_box v < 0)
    reverse_qp             the policy goes forward, the QP output reverses
    reverse_qp_solver_err  ... and that QP output is a solver error

Episodes use the same RNG scheme as `eval.py --visualize` (rollout seed = seed + ep, PRNGKey(rollout seed)),
so `--rollout-seeds 131,135` reproduces the episodes in seed_131_*.mp4 and seed_135_*.mp4.

Modes (what is executed; everything else is logged the same way):
    full    : a_exec = squash(u_qp)   exactly like eval.py (default)
    no_cbf  : a_exec = squash(u_box)  counterfactual: same policy, CBF rows removed
    raw_qp  : a_exec = u_qp           counterfactual: QP output executed without the tanh squash

Outputs in <save-dir>/diagnose_<ckpt>_<mode>/ :
    ep_<rollout seed>_<outcome>.png   time-series plots (selected episodes)
    ep_<rollout seed>_<outcome>.csv   per-step log (selected episodes)
    summary.csv                       one row per episode, all episodes
    summary.json                      aggregate attribution (printed too)

Examples:
    python scripts/diagnose_qp.py --save-dir RUN --checkpoint RUN/ckpt_X.pkl --rollout-seeds 131,135
    python scripts/diagnose_qp.py --save-dir RUN --checkpoint RUN/ckpt_X.pkl --episodes 50 --only collision
    python scripts/diagnose_qp.py --save-dir RUN --checkpoint RUN/ckpt_X.pkl --episodes 50 --mode no_cbf --plots 0
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OmegaConf.register_new_resolver("add", lambda *v: sum(v), replace=True)
OmegaConf.register_new_resolver("mul", lambda *v: math.prod(v), replace=True)

from eval import Evaluator  # noqa: E402  (config, env_cfg, hparams, geometry, render settings, same caches)

MODES = ("full", "no_cbf", "raw_qp")
REVERSE_V = -0.05     # executed v below this counts as reversing (m/s)
ACTIVE_TOL = 1e-3     # ||u_qp - u_box|| above this: the CBF rows changed the action
VIOL_TOL = 1e-4       # CBF residual above this: the row is broken
PRE_COLLISION = 10    # steps before a collision used for the collision verdict


# ------------------------------------------------------------------------------------------------------------
# Model adapter: get every pipeline stage out of one model call
# ------------------------------------------------------------------------------------------------------------

def _qp_family(model_module):
    name = model_module.__name__
    if not hasattr(model_module, "_actor_outputs") or not hasattr(model_module, "build_qp_context"):
        return None  # ppo_* : no safety layer
    if "diff_cbf" in name:
        return "cbf"
    if "diff_cvar" in name:
        return "cvar"
    raise ValueError(f"unknown QP model {name}")


def make_stage_fn(model_module, hparams, use_images):
    """Returns stages(params, obs, img_hist) -> dict of (1, ...) arrays. Pure JAX, jit/vmap friendly."""
    import jax.numpy as jnp

    family = _qp_family(model_module)
    to_env = model_module.policy_action_to_env_action

    if family is None:
        def stages(params, obs, img_hist):
            kw = {"image_obs": img_hist} if use_images else {}
            u = model_module.policy_action_mean(params, hparams, obs, **kw)  # pre-tanh mean
            a = to_env(params, u)
            nan_k = jnp.full((1, 1), jnp.nan, dtype=jnp.float32)
            return {"u_nom": u, "u_box": u, "u_qp": u, "a_box": a, "a_qp": a,
                    "gain": nan_k, "r_safe": nan_k, "h": nan_k, "mask": jnp.zeros((1, 1)), "slack": nan_k,
                    "res_box": nan_k, "res_qp": nan_k, "res_exec_qp": nan_k, "res_exec_box": nan_k,
                    "topk_ids": jnp.full((1, 1), -1, jnp.int32), "qp_rel": jnp.zeros((1, 1, 2)),
                    "qp_q": jnp.zeros((1, 2, 2)), "qp_p": jnp.zeros((1, 2)),
                    "qp_g": jnp.zeros((1, 1, 2)), "qp_h": jnp.zeros((1, 1))}
        return stages, family

    from model import jax_cbf_qp, jax_cvar_qp

    qp_mod = jax_cbf_qp if family == "cbf" else jax_cvar_qp
    takes_images = "image_obs" in inspect.signature(model_module._actor_outputs).parameters
    unicycle = hparams.robot_type != "single_integrator"
    eps = float(getattr(hparams, "lookahead_distance", 0.0)) if unicycle else 0.0

    def constraints(params, qp_obs, gain, r_safe):
        if family == "cbf":
            return qp_mod.cbf_constraints(hparams, qp_obs, gain, r_safe)
        return qp_mod._cbf_constraints(params["actor"], hparams, qp_obs, gain, r_safe)

    def stages(params, obs, img_hist):
        ctx = model_module.build_qp_context(obs, hparams)
        if takes_images:
            out = model_module._actor_outputs(params, hparams, obs, img_hist, qp_context=ctx)
        else:
            out = model_module._actor_outputs(params, hparams, obs, qp_context=ctx)
        _latent, qp_obs, nominal_xy, gain, r_safe, u_qp, slack = out

        # unconstrained optimum of the QP cost (J^-1 nominal_xy for the unicycle, nominal_xy for single int.)
        if unicycle:
            q, p = qp_mod._unicycle_qp_objective(hparams, qp_obs, nominal_xy)
        else:
            q, p = qp_mod._single_integrator_qp_objective(hparams, qp_obs, nominal_xy)
        u_nom = jnp.linalg.solve(q, -p[..., None])[..., 0].astype(jnp.float32)
        low = jnp.asarray(params["action_low"], jnp.float32)
        high = jnp.asarray(params["action_high"], jnp.float32)
        u_box = jnp.clip(u_nom, low, high)

        a_box = to_env(params, u_box)
        a_qp = to_env(params, u_qp)

        g, h_qp, mask = constraints(params, qp_obs, gain, r_safe)
        g = g * mask[:, :, None]  # padded rows are already zero; keeps the stored QP exact

        def residual(u):  # G u - h_qp per row, > 0 = row broken; masked rows -> -inf
            r = jnp.sum(g * u[:, None, :].astype(g.dtype), axis=2) - h_qp
            return jnp.where(mask > 0.5, r, -jnp.inf).astype(jnp.float32)

        # barrier value of every row at the lookahead point (display only, same R as the QP)
        rel = qp_obs[:, 6:].reshape((qp_obs.shape[0], -1, 6))[:, :, 0:2]
        theta = qp_obs[:, 4]
        heading = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=1)[:, None, :]
        look = rel + eps * heading
        r_rows = jnp.broadcast_to(jnp.asarray(r_safe, jnp.float32).reshape((r_safe.shape[0], -1)), mask.shape) + eps
        h = jnp.where(mask > 0.5, jnp.sum(look * look, axis=2) - r_rows ** 2, jnp.nan)

        k = mask.shape[1]
        return {
            "u_nom": u_nom, "u_box": u_box, "u_qp": u_qp.astype(jnp.float32),
            "a_box": a_box, "a_qp": a_qp,
            "gain": jnp.broadcast_to(jnp.asarray(gain, jnp.float32).reshape((gain.shape[0], -1)), (1, k)),
            "r_safe": r_rows - eps, "h": h.astype(jnp.float32), "mask": mask.astype(jnp.float32),
            "slack": slack.astype(jnp.float32),
            "res_box": residual(u_box), "res_qp": residual(u_qp),
            "res_exec_qp": residual(a_qp),    # executed action in full mode
            "res_exec_box": residual(a_box),  # executed action in no_cbf mode
            "topk_ids": ctx["qp_topk_ids"].astype(jnp.int32),
            "qp_rel": rel.astype(jnp.float32),  # robot - human (truth) or robot - estimate (lidar)
            # the QP itself (float64), so every step can be re-solved offline (--check-solver)
            "qp_q": q.astype(jnp.float64), "qp_p": p.astype(jnp.float64),
            "qp_g": g.astype(jnp.float64), "qp_h": h_qp.astype(jnp.float64),
        }

    return stages, family


# ------------------------------------------------------------------------------------------------------------
# Rollout: same structure and RNG as Evaluator._visualize_rollout_fn
# ------------------------------------------------------------------------------------------------------------

def make_rollout(ev: Evaluator, mode: str):
    import jax
    import jax.numpy as jnp

    from env.jax_social_nav import compute_distances, fixed_order_policy_obs_from_state, reset_env, step_env

    env_cfg = ev._env_cfg()
    model_module = ev._model_module()
    hparams = ev._hparams()
    history_len = int(ev.config.model.history_len)
    render_cfg, image_history_len = ev._render_settings()
    use_images = render_cfg is not None
    geometry = ev._geometry()
    use_lidar = geometry is not None
    max_steps = int(env_cfg.max_steps)
    if use_images:
        from env.jax_image_renderer import init_image_history, render_policy_frame
    if use_lidar:
        from env import jax_tracker

    stages, family = make_stage_fn(model_module, hparams, use_images)
    if family is None and mode != "full":
        raise ValueError(f"--mode {mode} needs a QP model; {model_module.__name__} has no safety layer")

    def episode(params, rng):
        rng, reset_key = jax.random.split(rng)
        state = reset_env(env_cfg, reset_key, 1)
        if use_lidar:
            history, tracker = jax_tracker.init_lidar_obs_history(env_cfg, geometry, state, history_len, reset_key)
        else:
            frame = fixed_order_policy_obs_from_state(env_cfg, state)
            history = jnp.repeat(frame[:, None, :], history_len, axis=1)
            tracker = None
        img_hist = (init_image_history(render_policy_frame(env_cfg, state, render_cfg), image_history_len)
                    if use_images else None)

        def body(carry, _):
            state, history, img_hist, tracker, rng = carry
            s = stages(params, history.reshape((1, -1)), img_hist)
            if mode == "full":
                action = s["a_qp"]
            elif mode == "no_cbf":
                action = s["a_box"]
            else:  # raw_qp
                action = s["u_qp"]
            rng, step_key = jax.random.split(rng)
            next_state, reward, done, metrics = step_env(env_cfg, state, action, step_key)
            if use_lidar:
                next_frame, next_tracker = jax_tracker.lidar_frame_step(
                    env_cfg, geometry, tracker, next_state, step_key, jnp.zeros((1,), dtype=bool))
            else:
                next_frame = fixed_order_policy_obs_from_state(env_cfg, next_state)
                next_tracker = None
            next_history = jnp.concatenate([history[:, 1:, :], next_frame[:, None, :]], axis=1)
            if use_images:
                next_img = render_policy_frame(env_cfg, next_state, render_cfg)
                next_img_hist = jnp.concatenate([img_hist[:, 1:], next_img[:, None]], axis=1)
            else:
                next_img_hist = None

            # geometry of the state the action was chosen in
            dist_goal, min_clear = compute_distances(env_cfg, state)
            clear_all = (jnp.linalg.norm(state.human_positions[0] - state.robot_state[0, None, 0:2], axis=-1)
                         - env_cfg.robot_radius - state.human_radii[0])
            clear_all = jnp.where(state.human_mask[0] > 0.5, clear_all, jnp.inf)
            goal_rel = state.goal_pos[0] - state.robot_state[0, 0:2]
            bearing = jnp.arctan2(goal_rel[1], goal_rel[0]) - state.robot_state[0, 2]
            bearing = jnp.arctan2(jnp.sin(bearing), jnp.cos(bearing))
            rec = {k: v[0] for k, v in s.items()}
            rec.update({
                "exec": action[0].astype(jnp.float32),
                "applied": next_state.robot_action[0].astype(jnp.float32),  # after env clip / delay
                "pose": state.robot_state[0].astype(jnp.float32),
                "dist_goal": dist_goal[0], "bearing": bearing, "min_clear": min_clear[0],
                "nearest_id": jnp.argmin(clear_all).astype(jnp.int32),
                "human_xy": state.human_positions[0].astype(jnp.float32),
                "next_min_clear": metrics["min_clearance"][0],
                "reward": reward[0], "done": done[0] > 0.5,
                "success": metrics["success"][0] > 0.5, "collision": metrics["collision"][0] > 0.5,
            })
            return (next_state, next_history, next_img_hist, next_tracker, rng), rec

        _, recs = jax.lax.scan(body, (state, history, img_hist, tracker, rng), None, length=max_steps)
        return recs

    return jax.jit(jax.vmap(episode, in_axes=(None, 0))), family, bool(use_lidar)


# ------------------------------------------------------------------------------------------------------------
# Host-side analysis
# ------------------------------------------------------------------------------------------------------------

def _sign_flips(x, thresh=0.05):
    s = np.sign(np.where(np.abs(x) < thresh, 0.0, x))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1])) if s.size > 1 else 0


def _max_rows(x):
    x = np.where(np.isfinite(x), x, -np.inf)
    m = np.max(x, axis=-1)
    return np.where(np.isfinite(m), m, np.nan)


def _qp_cost(u, q, p, g, h, w):
    """Cost of the slack QP with the slack eliminated: the optimal slack is max(0, g u - h).
    qpth minimises 0.5 z'Qz + p'z with the slack block 2*w*I, i.e. w * ||s||^2."""
    r = np.maximum(g @ u - h, 0.0)
    return 0.5 * u @ q @ u + p @ u + w * r @ r, q @ u + p + 2.0 * w * (g.T @ r)


def reference_solve(q, p, g, h, w, low, high, starts):
    """Exact optimum of the same QP: strictly convex in u (Q > 0), box bounds -> L-BFGS-B is global."""
    from scipy.optimize import minimize

    best = None
    for u0 in starts:
        res = minimize(_qp_cost, np.clip(u0, low, high), args=(q, p, g, h, w), jac=True, method="L-BFGS-B",
                       bounds=list(zip(low, high)), options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 1000})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


def check_solver(r, n, w, low, high):
    """Re-solve every step where the CBF rows mattered (nominal breaks a row, or the QP moved the action).
    Returns u_ref (n, 2) (NaN where not checked) and the cost gap f(u_qp) - f(u_ref) (>= 0)."""
    u_ref = np.full((n, 2), np.nan)
    gap = np.zeros(n)
    needed = _max_rows(r["res_box"]) > VIOL_TOL
    moved = np.linalg.norm(r["u_qp"] - r["u_box"], axis=1) > ACTIVE_TOL
    for i in np.flatnonzero(needed | moved):
        q, p, g, h = r["qp_q"][i], r["qp_p"][i], r["qp_g"][i], r["qp_h"][i]
        u_ref[i], f_ref = reference_solve(q, p, g, h, w, low, high, (r["u_qp"][i], r["u_box"][i], np.zeros(2)))
        gap[i] = _qp_cost(r["u_qp"][i].astype(np.float64), q, p, g, h, w)[0] - f_ref
    return u_ref, gap


def analyse_episode(r, n, mode, lidar, solver=None):
    """r: dict of per-step arrays (already cut to n steps). Returns one summary row.
    solver: (w, low, high) to re-solve the QP with a reference solver, or None."""
    exec_v = r["exec"][:, 0]
    box_v = r["a_box"][:, 0]
    delta = np.linalg.norm(r["u_qp"] - r["u_box"], axis=1)
    active = delta > ACTIVE_TOL
    # If u_box already satisfies every row, (u_box, s = 0) is feasible and minimises both cost terms, so it is
    # THE optimum (the cost is strictly convex). Any QP change at such a step is a solver error.
    needed = _max_rows(r["res_box"]) > VIOL_TOL
    spurious = active & ~needed
    if solver is not None and np.isfinite(r["res_box"]).any():
        u_ref, gap = check_solver(r, n, *solver)
        ref_err = np.where(np.isfinite(u_ref[:, 0]), np.linalg.norm(r["u_qp"] - u_ref, axis=1), 0.0)
        solver_err = spurious | ((ref_err > 1e-2) & (gap > 1e-6 * (1.0 + np.abs(gap))))
    else:
        u_ref, gap, ref_err, solver_err = np.full((n, 2), np.nan), np.zeros(n), np.zeros(n), spurious
    r["u_ref"], r["solver_err"] = u_ref, solver_err  # for the plots and the per-step CSV
    rev = exec_v < REVERSE_V
    res_exec = r["res_exec_box"] if mode == "no_cbf" else (r["res_qp"] if mode == "raw_qp" else r["res_exec_qp"])
    res_exec_max = _max_rows(res_exec)
    res_qp_max = _max_rows(r["res_qp"])
    squash_broke = (res_qp_max <= VIOL_TOL) & (res_exec_max > VIOL_TOL)

    outcome = "success" if r["success"][-1] else ("collision" if r["collision"][-1] else "timeout")
    row = {
        "outcome": outcome, "steps": n,
        "reverse_steps": int(rev.sum()),
        "reverse_policy": int((rev & (box_v < REVERSE_V)).sum()),           # policy alone already reverses
        "reverse_qp": int((rev & (box_v >= REVERSE_V)).sum()),              # policy goes forward, QP reverses
        "reverse_qp_solver_err": int((rev & (box_v >= REVERSE_V) & solver_err).sum()),  # ... and the QP is wrong
        "v_flips_exec": _sign_flips(exec_v), "v_flips_policy": _sign_flips(box_v),
        "w_flips_exec": _sign_flips(r["exec"][:, 1]), "w_flips_policy": _sign_flips(r["a_box"][:, 1]),
        "qp_active_frac": float(active.mean()),
        "qp_needed_steps": int(needed.sum()),       # nominal breaks a CBF row: the QP has to act
        "qp_spurious_steps": int(spurious.sum()),   # QP changed an action that was already safe
        "solver_err_steps": int(solver_err.sum()),  # QP answer differs from the exact optimum
        "max_ref_err": float(np.max(ref_err)) if n else 0.0,
        "slack_steps": int((np.nansum(r["slack"], axis=1) > VIOL_TOL).sum()),
        "qp_outside_box_steps": int(np.any((r["u_qp"] < r["box_low"] - 1e-4) | (r["u_qp"] > r["box_high"] + 1e-4),
                                           axis=1).sum()),
        "exec_violation_steps": int((res_exec_max > VIOL_TOL).sum()),
        "squash_broke_steps": int(squash_broke.sum()),
        "min_clear": float(np.min(r["min_clear"])),
        "final_dist_goal": float(r["dist_goal"][-1]),
    }
    if outcome == "collision":
        row.update(collision_verdict(r, n, active, res_exec_max, squash_broke, lidar, solver_err, mode))
    return row


def collision_verdict(r, n, active, res_exec_max, squash_broke, lidar, solver_err, mode):
    c = n - 1
    w = slice(max(0, c - PRE_COLLISION + 1), c + 1)
    hid = int(r["nearest_id"][c])
    human = r["human_xy"][c, hid]
    robot = r["pose"][c, :2]
    # is the human we hit one of the QP rows at the last step?
    if lidar:  # rows are tracker estimates: match by position
        est = robot[None, :] - r["qp_rel"][c]
        ok = r["mask"][c] > 0.5
        d = np.where(ok, np.linalg.norm(est - human[None, :], axis=1), np.inf)
        covered = bool(np.min(d) < 0.5) if d.size else False
        row_id = int(np.argmin(d)) if covered else -1
    else:
        ids = r["topk_ids"][c]
        covered = bool(np.any((ids == hid) & (r["mask"][c] > 0.5)))
        row_id = int(np.argmax(ids == hid)) if covered else -1
    slack_win = float(np.nanmax(r["slack"][w])) if np.isfinite(r["slack"][w]).any() else float("nan")

    if mode == "no_cbf":
        verdict = "counterfactual run without CBF rows (compare with --mode full on the same seed)"
    elif not covered:
        verdict = "human not in the QP rows (top-k / perception miss)"
    elif solver_err[w].any():
        verdict = "QP solver returned a wrong answer just before the hit"
    elif slack_win > VIOL_TOL:
        verdict = "QP used slack (constraint could not be met, or kappa too permissive)"
    elif mode == "full" and squash_broke[w].any():
        verdict = "QP output was safe but the squash after the QP broke the constraint"
    elif not active[w].any():
        verdict = "QP never activated: constraint satisfied but not conservative enough (h, R, lookahead)"
    else:
        verdict = "QP active and satisfied: check the constant-velocity prediction / dynamics mismatch"
    return {
        "hit_human": hid, "hit_in_qp_rows": covered, "hit_row": row_id,
        "gain_at_hit_row": float(r["gain"][c, row_id]) if row_id >= 0 else float("nan"),
        "pre_coll_qp_active": int(active[w].sum()), "pre_coll_slack_max": slack_win,
        "pre_coll_exec_violation": int((res_exec_max[w] > VIOL_TOL).sum()),
        "pre_coll_solver_err": int(solver_err[w].sum()),
        "verdict": verdict,
    }


# ------------------------------------------------------------------------------------------------------------
# Plots and per-step CSV
# ------------------------------------------------------------------------------------------------------------

def plot_episode(path, r, n, dt, mode, title, row):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(n) * dt
    active = np.linalg.norm(r["u_qp"] - r["u_box"], axis=1) > ACTIVE_TOL
    fig, ax = plt.subplots(5, 1, figsize=(12, 13), sharex=True)

    def shade(a):
        for i in np.flatnonzero(active):
            a.axvspan(t[i] - dt / 2, t[i] + dt / 2, color="orange", alpha=0.15, lw=0)

    def end_line(a):
        if row["outcome"] == "collision":
            a.axvline(t[-1], color="red", lw=1.5)
        elif row["outcome"] == "success":
            a.axvline(t[-1], color="green", lw=1.5)

    for j, (name, unit) in enumerate((("v", "m/s"), ("omega", "rad/s"))):
        a = ax[j]
        shade(a)
        a.step(t, r["a_box"][:, j], where="mid", color="tab:blue", lw=1.6, label="policy only: squash(u_box)")
        a.step(t, r["a_qp"][:, j], where="mid", color="tab:red", lw=1.2, label="after QP: squash(u_qp)")
        lim = 1.4 * float(np.max(np.abs(r["a_box"][:, j]), initial=1.6))  # QP outputs outside the box are cut
        a.step(t, np.clip(r["u_qp"][:, j], -lim, lim), where="mid", color="tab:red", lw=0.8, ls=":",
               label="u_qp (QP output, pre-squash, clipped to axis)")
        a.set_ylim(-lim * 1.05, lim * 1.05)
        if mode != "full":
            a.step(t, r["exec"][:, j], where="mid", color="k", lw=1.0, ls="--", label=f"executed ({mode})")
        if np.isfinite(r["u_ref"][:, j]).any():
            a.plot(t, r["u_ref"][:, j], ".", color="tab:green", ms=3, label="exact QP optimum (reference)")
        bad = r["solver_err"]
        if bad.any():
            a.plot(t[bad], np.clip(r["u_qp"][bad, j], -lim, lim), "x", color="magenta", ms=6, mew=1.5,
                   label="QP solver error")
        if j == 0:
            rev = r["exec"][:, 0] < REVERSE_V
            a.plot(t[rev], r["exec"][rev, 0], "v", color="k", ms=4, label="reversing")
        a.axhline(0, color="grey", lw=0.6)
        a.set_ylabel(f"{name} [{unit}]")
        a.legend(loc="upper right", fontsize=7, ncol=2)
        end_line(a)

    a = ax[2]
    shade(a)
    res_name = {"full": "res_exec_qp", "no_cbf": "res_exec_box", "raw_qp": "res_qp"}[mode]
    a.plot(t, _max_rows(r["res_box"]), color="tab:blue", lw=1.2, label="policy only (u_box)")
    a.plot(t, _max_rows(r["res_qp"]), color="tab:red", lw=1.2, label="QP output (u_qp)")
    a.plot(t, _max_rows(r[res_name]), color="k", lw=1.0, ls="--", label="executed action")
    a.plot(t, np.nanmax(r["slack"], axis=1), color="purple", lw=1.0, ls=":", label="slack (max row)")
    a.axhline(0, color="grey", lw=0.6)
    a.set_ylabel("CBF residual\nmax row (>0 broken)")
    a.set_yscale("symlog", linthresh=0.1)
    a.legend(loc="upper right", fontsize=7, ncol=2)
    end_line(a)

    a = ax[3]
    shade(a)
    a.plot(t, r["min_clear"], color="k", lw=1.4, label="true min clearance [m]")
    a.axhline(0.25, color="grey", lw=0.6, ls="--", label="discomfort 0.25 m")
    a.axhline(0.0, color="red", lw=0.6)
    a.set_ylabel("clearance [m]")
    b = a.twinx()
    hmin = np.nanmin(np.where(r["mask"] > 0.5, r["h"], np.nan), axis=1) if np.isfinite(r["h"]).any() else np.full(n, np.nan)
    b.plot(t, hmin, color="tab:green", lw=1.0, label="min h over QP rows [m^2]")
    first = np.where(r["mask"][:, 0] > 0.5, r["gain"][:, 0], np.nan)
    b.plot(t, first, color="tab:olive", lw=1.0, ls=":", label="kappa/beta, row 0 (nearest)")
    b.set_ylabel("h [m^2] / gain")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7, ncol=2)
    end_line(a)

    a = ax[4]
    a.plot(t, r["dist_goal"], color="k", lw=1.4, label="distance to goal [m]")
    a.set_ylabel("goal dist [m]")
    a.set_xlabel("time [s]   (orange = CBF rows changed the action)")
    b = a.twinx()
    b.plot(t, np.degrees(r["bearing"]), color="tab:purple", lw=1.0, label="goal bearing [deg]")
    b.axhline(0, color="grey", lw=0.6)
    b.set_ylabel("bearing [deg]")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7)
    end_line(a)

    sub = (f"QP output outside the action box: {row['qp_outside_box_steps']} steps | "
           f"reverse steps {row['reverse_steps']} (policy {row['reverse_policy']}, QP {row['reverse_qp']}, "
           f"of which solver error {row['reverse_qp_solver_err']}) | solver errors {row['solver_err_steps']} | "
           f"v flips exec/policy {row['v_flips_exec']}/{row['v_flips_policy']} | "
           f"QP active {100 * row['qp_active_frac']:.0f}% | exec violations {row['exec_violation_steps']}")
    if "verdict" in row:
        sub += f"\ncollision: {row['verdict']}"
    fig.suptitle(f"{title}\n{sub}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_steps_csv(path, r, n, dt, mode):
    res_name = {"full": "res_exec_qp", "no_cbf": "res_exec_box", "raw_qp": "res_qp"}[mode]
    cols = {
        "t": np.arange(n) * dt,
        "x": r["pose"][:, 0], "y": r["pose"][:, 1], "theta": r["pose"][:, 2],
        "dist_goal": r["dist_goal"], "bearing_deg": np.degrees(r["bearing"]), "min_clear": r["min_clear"],
        "v_nom": r["u_nom"][:, 0], "w_nom": r["u_nom"][:, 1],
        "v_box": r["u_box"][:, 0], "w_box": r["u_box"][:, 1],
        "v_qp": r["u_qp"][:, 0], "w_qp": r["u_qp"][:, 1],
        "v_policy_sq": r["a_box"][:, 0], "w_policy_sq": r["a_box"][:, 1],
        "v_qp_sq": r["a_qp"][:, 0], "w_qp_sq": r["a_qp"][:, 1],
        "v_exec": r["exec"][:, 0], "w_exec": r["exec"][:, 1],
        "v_applied": r["applied"][:, 0], "w_applied": r["applied"][:, 1],
        "qp_delta": np.linalg.norm(r["u_qp"] - r["u_box"], axis=1),
        "slack_max": np.nanmax(r["slack"], axis=1),
        "res_box_max": _max_rows(r["res_box"]), "res_qp_max": _max_rows(r["res_qp"]),
        "res_exec_max": _max_rows(r[res_name]),
        "h_min": np.nanmin(np.where(r["mask"] > 0.5, r["h"], np.nan), axis=1) if np.isfinite(r["h"]).any() else np.full(n, np.nan),
        "v_ref": r["u_ref"][:, 0], "w_ref": r["u_ref"][:, 1], "solver_err": r["solver_err"].astype(float),
        "reward": r["reward"],
    }
    k = r["gain"].shape[1]
    for i in range(k):
        cols[f"gain_{i}"] = np.where(r["mask"][:, i] > 0.5, r["gain"][:, i], np.nan)
        cols[f"h_{i}"] = r["h"][:, i]
        cols[f"slack_{i}"] = r["slack"][:, i]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols.keys())
        for row in zip(*cols.values()):
            w.writerow([f"{float(v):.5g}" for v in row])


# ------------------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------------------

def aggregate(rows):
    def tot(key, sub=None):
        rs = [r for r in rows if sub is None or r["outcome"] == sub]
        return int(sum(r[key] for r in rs))

    out = {"episodes": len(rows)}
    for o in ("success", "collision", "timeout"):
        out[f"{o}_rate"] = float(np.mean([r["outcome"] == o for r in rows])) if rows else 0.0
    rev = tot("reverse_steps")
    out.update({
        "reverse_steps": rev,
        "reverse_from_policy": tot("reverse_policy"),
        "reverse_from_qp": tot("reverse_qp"),
        "reverse_from_qp_share": (tot("reverse_qp") / rev) if rev else 0.0,
        "reverse_from_qp_solver_err": tot("reverse_qp_solver_err"),
        "v_flips_exec": tot("v_flips_exec"), "v_flips_policy": tot("v_flips_policy"),
        "w_flips_exec": tot("w_flips_exec"), "w_flips_policy": tot("w_flips_policy"),
        "qp_active_frac_mean": float(np.mean([r["qp_active_frac"] for r in rows])) if rows else 0.0,
        "qp_needed_steps": tot("qp_needed_steps"),
        "qp_spurious_steps": tot("qp_spurious_steps"),
        "solver_err_steps": tot("solver_err_steps"),
        "episodes_with_solver_err": int(sum(r["solver_err_steps"] > 0 for r in rows)),
        "exec_violation_steps": tot("exec_violation_steps"),
        "squash_broke_steps": tot("squash_broke_steps"),
        "slack_steps": tot("slack_steps"),
        "qp_outside_box_steps": tot("qp_outside_box_steps"),
        "mean_steps_success": float(np.mean([r["steps"] for r in rows if r["outcome"] == "success"]))
        if any(r["outcome"] == "success" for r in rows) else float("nan"),
    })
    verdicts = {}
    for r in rows:
        if "verdict" in r:
            verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    out["collision_verdicts"] = verdicts
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="", choices=["", "cpu", "cuda", "auto"])
    ap.add_argument("--rollout-seeds", default="", help="exact episodes, e.g. 131,135 (= seed_131_*.mp4)")
    ap.add_argument("--seeds", default="", help="eval.py style base seeds (default 100,200,...,1000)")
    ap.add_argument("--episodes", type=int, default=10, help="episodes per base seed (eval.py style)")
    ap.add_argument("--mode", default="full", choices=MODES)
    ap.add_argument("--only", default="all", choices=["all", "collision", "success", "timeout"],
                    help="which episodes get plots/CSVs (summary always covers all)")
    ap.add_argument("--plots", type=int, default=20, help="max episodes to plot (0 = summary only)")
    ap.add_argument("--batch", type=int, default=16, help="episodes simulated together")
    ap.add_argument("--no-check-solver", action="store_true",
                    help="skip re-solving the QP with the scipy reference (faster)")
    args = ap.parse_args()

    if args.rollout_seeds:
        rollout_seeds = [int(s) for s in args.rollout_seeds.split(",") if s.strip()]
    else:
        base = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else list(range(100, 1001, 100))
        rollout_seeds = [b + e for b in base for e in range(args.episodes)]

    ev = Evaluator(args.save_dir, device=args.device or None)
    ev._configure_jax()  # sets JAX_ENABLE_X64 before jax is imported, like the trainer and eval.py
    import jax
    from trainer.jax_checkpoint import load_jax_checkpoint

    if not jax.config.jax_enable_x64:  # the QP solver needs float64; float32 changes its answers
        raise RuntimeError("jax was imported before x64 was enabled; run this script directly")

    params = load_jax_checkpoint(Path(args.checkpoint))["params"]
    env_cfg = ev._env_cfg()
    dt = float(env_cfg.dt)
    rollout, family, lidar = make_rollout(ev, args.mode)
    box_low = np.asarray(params["action_low"], np.float64)
    box_high = np.asarray(params["action_high"], np.float64)
    solver = None
    if family is not None and not args.no_check_solver:
        solver = (float(ev._hparams().qp_slack_weight), np.asarray(params["action_low"], np.float64),
                  np.asarray(params["action_high"], np.float64))
    out_dir = Path(args.save_dir) / f"diagnose_{Path(args.checkpoint).stem}_{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"model {ev.config.model.type} | safety layer: {family or 'none'} | geometry: "
          f"{'lidar/tracked' if lidar else 'ground truth'} | mode {args.mode} | {len(rollout_seeds)} episodes")

    rows, plotted = [], 0
    batch = min(args.batch, len(rollout_seeds))
    for start in range(0, len(rollout_seeds), batch):
        chunk = rollout_seeds[start:start + batch]
        padded = chunk + [chunk[-1]] * (batch - len(chunk))
        keys = jax.numpy.stack([jax.random.PRNGKey(int(s)) for s in padded])
        recs = jax.device_get(rollout(params, keys))
        for e, seed in enumerate(chunk):
            done = np.asarray(recs["done"][e])
            n = int(np.argmax(done)) + 1 if done.any() else done.shape[0]
            r = {k: np.asarray(v[e][:n]) for k, v in recs.items()}
            r["box_low"], r["box_high"] = box_low, box_high
            row = {"rollout_seed": seed, **analyse_episode(r, n, args.mode, lidar, solver)}
            rows.append(row)
            if plotted < args.plots and args.only in ("all", row["outcome"]):
                stem = out_dir / f"ep_{seed}_{row['outcome']}"
                plot_episode(stem.with_suffix(".png"), r, n, dt, args.mode,
                             f"{ev.config.model.type} | rollout seed {seed} | {row['outcome']} | mode {args.mode}", row)
                write_steps_csv(stem.with_suffix(".csv"), r, n, dt, args.mode)
                plotted += 1
        print(f"  {min(start + batch, len(rollout_seeds))}/{len(rollout_seeds)} episodes")

    keys = list(dict.fromkeys(k for r in rows for k in r))  # union of columns, first-seen order
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    agg = aggregate(rows)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2))

    print(json.dumps(agg, indent=2))
    print(f"\nplots: {plotted}  ->  {out_dir}")


if __name__ == "__main__":
    main()
