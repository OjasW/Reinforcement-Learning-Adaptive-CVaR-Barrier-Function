"""Deterministic evaluation for the supported JAX GNN policy."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from env.jax_social_nav import (
    config_from_omegaconf,
    fixed_order_policy_obs_from_state,
    reset_env_with_keys,
    step_env,
)
from env.jax_image_renderer import init_image_history  # [IMG] frames: jax_tracker.policy_image
from env import jax_tracker  # [LIDAR]


DEFAULT_EVAL_SEEDS = tuple(range(100, 1001, 100))


def _eval_seed_values(episodes, seeds=None):
    base_seeds = DEFAULT_EVAL_SEEDS if seeds is None else tuple(int(seed) for seed in seeds)
    if not base_seeds:
        raise ValueError("at least one evaluation seed is required")
    episodes = int(episodes)
    if episodes <= 0:
        raise ValueError("episodes must be > 0")
    seed_values = []
    for seed in base_seeds:
        for episode in range(episodes):
            seed_values.append(int(seed) + episode)
    return np.asarray(seed_values, dtype=np.uint32)


def _select_tree_by_active(active, old_tree, new_tree):
    def select(old_value, new_value):
        shape = (active.shape[0],) + (1,) * (new_value.ndim - 1)
        return jnp.where(active.reshape(shape), new_value, old_value)

    return jax.tree_util.tree_map(select, old_tree, new_tree)


def _fixed_slot_policy_obs_from_state(env_cfg, state, model_humans):
    batch_size = state.robot_state.shape[0]
    model_humans = int(model_humans)
    if model_humans <= 0:
        raise ValueError("model_humans must be > 0")

    robot = jnp.concatenate(
        [
            state.robot_state[:, 0:2] - state.goal_pos,
            state.robot_vel,
            state.robot_state[:, 2:3],
            jnp.full((batch_size, 1), env_cfg.robot_radius, dtype=state.robot_state.dtype),
        ],
        axis=1,
    )
    rel = state.robot_state[:, None, 0:2] - state.human_positions
    blocks = jnp.concatenate(
        [
            rel,
            state.human_vels,
            state.human_radii[..., None],
            state.human_mask[..., None],
        ],
        axis=-1,
    )
    dists = jnp.linalg.norm(rel, axis=-1)
    sort_key = jnp.where(state.human_mask > 0.5, dists, jnp.inf)
    selected = jnp.argsort(sort_key, axis=1)
    selected_blocks = jnp.take_along_axis(blocks, selected[..., None], axis=1)
    valid = jnp.take_along_axis(state.human_mask, selected, axis=1) > 0.5
    selected_blocks = selected_blocks.at[:, :, 5].set(valid.astype(selected_blocks.dtype))
    selected_blocks = selected_blocks[:, :model_humans, :]
    pad_count = model_humans - int(selected_blocks.shape[1])
    if pad_count > 0:
        pad = jnp.zeros((batch_size, pad_count, 6), dtype=selected_blocks.dtype)
        selected_blocks = jnp.concatenate([selected_blocks, pad], axis=1)
    return jnp.concatenate([robot, selected_blocks.reshape((batch_size, -1))], axis=1).astype(jnp.float32)


def _policy_obs_frame_from_state(env_cfg, state, hparams):
    obs_frame_dim = int(getattr(hparams, "obs_frame_dim", 0))
    if obs_frame_dim >= 6 and (obs_frame_dim - 6) % 6 == 0:
        model_humans = (obs_frame_dim - 6) // 6
        if 0 < model_humans != int(env_cfg.num_humans):
            return _fixed_slot_policy_obs_from_state(env_cfg, state, model_humans)
    return fixed_order_policy_obs_from_state(env_cfg, state)

def _seed_keys(seed_values):
    """One reset key per episode, PRNGKey(seed + episode). Same keys as before the [SPEED] change."""
    return jnp.stack([jax.random.PRNGKey(int(seed)) for seed in seed_values], axis=0)

# [SPEED] Compiled-loop cache.
_EVAL_FN_CACHE = {}

def _cached_eval_loop(hparams, env_cfg, policy_action_mean_fn, policy_action_to_env_action_fn,
                      render_cfg, image_history_len, geometry=None):
    cache_key = (id(hparams), id(env_cfg), policy_action_mean_fn, policy_action_to_env_action_fn,
                 render_cfg, int(image_history_len), geometry)  # [LIDAR] geometry is a hashable NamedTuple
    entry = _EVAL_FN_CACHE.get(cache_key)
    # identity check guards against a reused id() after garbage collection (the entry also keeps both alive)
    if entry is None or entry[0] is not hparams or entry[1] is not env_cfg:
        fn = jax.jit(
            lambda params, state, history, img_history, tracker: _eval_loop(
                params, hparams, env_cfg, state, history, img_history,
                policy_action_mean_fn, policy_action_to_env_action_fn, render_cfg, image_history_len,
                tracker=tracker, geometry=geometry,
            )
        )
        entry = (hparams, env_cfg, fn)
        _EVAL_FN_CACHE[cache_key] = entry
    return entry[2]

def _evaluate_seed_values(
    params,
    hparams,
    env_cfg,
    seed_values,
    policy_action_mean_fn=None,
    policy_action_to_env_action_fn=None,
    render_cfg=None,  # [IMG] None -> no images (MLP/GNN)
    image_history_len=4,  # [IMG]
    keys=None,  # [SPEED] precomputed reset keys
    loop_fn=None,  # [SPEED] cached compiled episode loop from _cached_eval_loop (None = build it here)
    geometry=None,  # [LIDAR] env.jax_tracker.LidarGeometry; None = ground-truth QP geometry
):
    """Evaluate all requested episodes as one batched JAX env rollout."""
    use_images = render_cfg is not None  # [IMG] static
    if policy_action_mean_fn is None or policy_action_to_env_action_fn is None:
        raise ValueError("policy functions must be provided by the selected model")
 
    if keys is None:
        keys = _seed_keys(seed_values)
    state = reset_env_with_keys(env_cfg, keys)
    batch_size = int(keys.shape[0])
    if geometry is not None:  # [LIDAR] first frame from the tracker
        history, tracker, scan = jax_tracker.init_lidar_obs_history(
            env_cfg, geometry, state, int(hparams.history_len), jax.random.PRNGKey(0), return_scan=True
        )
    else:
        frame = _policy_obs_frame_from_state(env_cfg, state, hparams)
        history = jnp.repeat(frame[:, None, :], int(hparams.history_len), axis=1)
        tracker = scan = None
    # [IMG] initial image history = first frame repeated (None when images are off)
    img_history = (
        init_image_history(jax_tracker.policy_image(env_cfg, render_cfg, geometry, state, tracker, scan),
                           image_history_len)  # [LIDAR-IMG]
        if use_images else None
    )
 
    # [SPEED] reset + first frames run exactly as before (eager), so episodes start from bit-identical states;
    # only the episode loop below is compiled once and reused.
    if loop_fn is None:
        loop_fn = lambda p, st, h, ih, tr: _eval_loop(
            p, hparams, env_cfg, st, h, ih, policy_action_mean_fn, policy_action_to_env_action_fn,
            render_cfg, image_history_len, tracker=tr, geometry=geometry,
        )
    return loop_fn(params, state, history, img_history, tracker)

def _eval_loop(params, hparams, env_cfg, state, history, img_history, policy_action_mean_fn,
               policy_action_to_env_action_fn, render_cfg, image_history_len, tracker=None, geometry=None):
    """[SPEED] The episode loop, moved unchanged out of _evaluate_seed_values so it can be jitted once.

    [LIDAR] With geometry, frames come from the tracker (carried in `tracker`) and perception errors are
    accumulated per episode for the report; they never reach the policy or the QP.
    """
    use_images = render_cfg is not None  # [IMG] static
    use_lidar = geometry is not None  # [LIDAR] static
    batch_size = int(state.robot_state.shape[0])
    zeros_b = jnp.zeros((batch_size,), dtype=jnp.float32)
    init_perception = (
        {name: zeros_b for name in ("pos_err_sum", "vel_err_sum", "matched", "missed", "false_tracks", "steps")}
        if use_lidar else None
    )
 
    init_done = jnp.zeros((batch_size,), dtype=bool)
    init_returns = jnp.zeros((batch_size,), dtype=jnp.float32)
    init_success = jnp.zeros((batch_size,), dtype=bool)
    init_collision = jnp.zeros((batch_size,), dtype=bool)
    init_timeout = jnp.zeros((batch_size,), dtype=bool)
    init_lengths = jnp.zeros((batch_size,), dtype=jnp.int32)
    init_min_clearance = jnp.full((batch_size,), jnp.inf, dtype=jnp.float32)
    init_key = jax.random.PRNGKey(0)
    max_steps = jnp.asarray(int(env_cfg.max_steps), dtype=jnp.int32)
    init_step = jnp.asarray(0, dtype=jnp.int32)
 
    def cond(carry):
        (
            _state,
            _history,
            _img_history,  # [IMG]
            _tracker,  # [LIDAR]
            _perception,
            done,
            _returns,
            _success,
            _collision,
            _timeout,
            _lengths,
            _min_clearance,
            _key,
            step,
        ) = carry
        return (step < max_steps) & (~jnp.all(done))
 
    def body(carry):
        (
            curr_state,
            curr_history,
            curr_img_history,  # [IMG]
            curr_tracker,  # [LIDAR]
            perception,
            done,
            returns,
            success,
            collision,
            timeout,
            lengths,
            min_clearance,
            key,
            step,
        ) = carry
        key, step_key = jax.random.split(key)
        policy_obs = curr_history.reshape((batch_size, -1))
        img_kw = {"image_obs": curr_img_history} if use_images else {}  # [IMG]
        policy_action = policy_action_mean_fn(params, hparams, policy_obs, **img_kw)  # [IMG]
        env_action = policy_action_to_env_action_fn(params, policy_action)
        next_state, reward, step_done, metrics = step_env(env_cfg, curr_state, env_action, step_key)
 
        active = ~done
        terminal = active & (step_done > 0.5)
        raw_collision = metrics["collision"] > 0.5
        raw_success = metrics["success"] > 0.5
        terminal_collision = terminal & raw_collision
        terminal_success = terminal & (~raw_collision) & raw_success
        terminal_timeout = terminal & (~terminal_collision) & (~terminal_success)
        next_done = done | terminal
        returns = returns + jnp.where(active, reward, 0.0)
        success = success | terminal_success
        collision = collision | terminal_collision
        timeout = timeout | terminal_timeout
        lengths = lengths + active.astype(jnp.int32)
        min_clearance = jnp.minimum(
            min_clearance,
            jnp.where(active, metrics["min_clearance"], jnp.inf),
        )
        selected_state = _select_tree_by_active(active, curr_state, next_state)
        if use_lidar:  # [LIDAR] scan + track while the episode runs; freeze the tracker once it has ended
            next_frame, stepped_tracker, step_scan = jax_tracker.lidar_frame_step(
                env_cfg, geometry, curr_tracker, selected_state, step_key, jnp.zeros((batch_size,), dtype=bool),
                return_scan=True,
            )
            next_tracker = _select_tree_by_active(active, curr_tracker, stepped_tracker)
            pm = jax_tracker.perception_metrics(
                selected_state, stepped_tracker, geometry.tracker, near_range=geometry.perception_range
            )
            a = active.astype(jnp.float32)
            perception = {
                "pos_err_sum": perception["pos_err_sum"] + a * pm["pos_err"] * pm["num_matched"],
                "vel_err_sum": perception["vel_err_sum"] + a * pm["vel_err"] * pm["num_matched"],
                "matched": perception["matched"] + a * pm["num_matched"],
                "missed": perception["missed"] + a * pm["missed"],
                "false_tracks": perception["false_tracks"] + a * pm["false_tracks"],
                "steps": perception["steps"] + a,
            }
        else:
            next_frame = _policy_obs_frame_from_state(env_cfg, selected_state, hparams)
            next_tracker = stepped_tracker = step_scan = None
        shifted_history = jnp.concatenate([curr_history[:, 1:, :], next_frame[:, None, :]], axis=1)
        next_history = jnp.where(active[:, None, None], shifted_history, curr_history)
        # [IMG] same rule as the vector history above: shift in a new image while the episode is running,
        # freeze it once the episode has ended (eval does not auto-reset)
        if use_images:
            next_image = jax_tracker.policy_image(  # [LIDAR-IMG] frozen below once the episode has ended
                env_cfg, render_cfg, geometry, selected_state, stepped_tracker, step_scan
            )
            shifted_img = jnp.concatenate([curr_img_history[:, 1:], next_image[:, None]], axis=1)
            next_img_history = jnp.where(active[:, None, None, None, None], shifted_img, curr_img_history)
        else:
            next_img_history = None
        return (
            selected_state,
            next_history,
            next_img_history,  # [IMG]
            next_tracker,  # [LIDAR]
            perception,
            next_done,
            returns,
            success,
            collision,
            timeout,
            lengths,
            min_clearance,
            key,
            step + 1,
        )
 
    (
        _state,
        _history,
        _img_history,  # [IMG]
        _tracker,  # [LIDAR]
        perception,
        done,
        returns,
        success,
        collision,
        timeout,
        lengths,
        min_clearance,
        _key,
        _step,
    ) = jax.lax.while_loop(
        cond,
        body,
        (
            state,
            history,
            img_history,  # [IMG]
            tracker,  # [LIDAR]
            init_perception,
            init_done,
            init_returns,
            init_success,
            init_collision,
            init_timeout,
            init_lengths,
            init_min_clearance,
            init_key,
            init_step,
        ),
    )
    timeout = timeout | (~done & ~success & ~collision)
    return returns, success, collision, timeout, lengths, min_clearance, perception


def _safe_mean_std(values):
    finite = np.asarray(values, dtype=np.float32).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None
    return float(np.mean(finite)), float(np.std(finite))


def _paper_metric_summary(success_np, lengths_np, min_clearance_np, dt):
    success_mask = success_np > 0.5
    traj_times = lengths_np.astype(np.float32) * float(dt)
    traj_time_mean, traj_time_std = _safe_mean_std(traj_times[success_mask])
    min_dist_mean, min_dist_std = _safe_mean_std(min_clearance_np[success_mask])
    return {
        "traj_time": traj_time_mean,
        "std_traj_time": traj_time_std,
        "min_dist": min_dist_mean,
        "std_min_dist": min_dist_std,
    }


def evaluate_jax_env(
    params,
    hparams,
    env_cfg_or_config,
    episodes=None,
    seeds=None,
    policy_action_mean_fn=None,
    safe_action_mean_fn=None,
    policy_action_to_env_action_fn=None,
    history_len=None,
    include_paper_metrics=False,
    render_cfg=None,  # [IMG]
    image_history_len=4,  # [IMG]
    geometry=None,  # [LIDAR]
):
    """Run deterministic evaluation using fixed-ID observation history."""
    env_cfg = env_cfg_or_config
    if not hasattr(env_cfg_or_config, "max_steps"):
        env_cfg = config_from_omegaconf(env_cfg_or_config)
    if policy_action_mean_fn is None and safe_action_mean_fn is not None:
        policy_action_mean_fn = safe_action_mean_fn

    seed_values = _eval_seed_values(1 if episodes is None else episodes, seeds=seeds)
    if policy_action_mean_fn is None or policy_action_to_env_action_fn is None:
        raise ValueError("policy functions must be provided by the selected model")
    # [SPEED] loop compiled once and reused; pass the same hparams/env_cfg objects each call to hit the cache
    loop_fn = _cached_eval_loop(hparams, env_cfg, policy_action_mean_fn, policy_action_to_env_action_fn,
                                render_cfg, image_history_len, geometry)  # [IMG] render settings are part of the key

    returns, success, collision, timeout, lengths, min_clearance, perception = _evaluate_seed_values(
        params,
        hparams,
        env_cfg,
        seed_values,
        policy_action_mean_fn=policy_action_mean_fn,
        policy_action_to_env_action_fn=policy_action_to_env_action_fn,
        render_cfg=render_cfg,  # [IMG]
        image_history_len=image_history_len,  # [IMG]
        loop_fn=loop_fn,  # [SPEED]
        geometry=geometry,  # [LIDAR]
    )
    returns_np = np.asarray(returns, dtype=np.float32)
    success_np = np.asarray(success, dtype=np.float32)
    collision_np = np.asarray(collision, dtype=np.float32)
    timeout_np = np.asarray(timeout, dtype=np.float32)
    lengths_np = np.asarray(lengths, dtype=np.int32)
    min_clearance_np = np.asarray(min_clearance, dtype=np.float32)
    total = int(returns_np.size)
    metrics = {
        "mean_return": float(np.mean(returns_np)),
        "std_return": float(np.std(returns_np)),
        "success_rate": float(success_np.sum()) / total,
        "collision_rate": float(collision_np.sum()) / total,
        "timeout_rate": float(timeout_np.sum()) / total,
    }
    if include_paper_metrics:
        metrics.update(_paper_metric_summary(success_np, lengths_np, min_clearance_np, float(env_cfg.dt)))
    if perception is not None:  # [LIDAR] errors near the robot, averaged over all evaluated steps
        p = {k: float(np.sum(np.asarray(v))) for k, v in perception.items()}
        metrics.update({
            "perception_pos_err": p["pos_err_sum"] / max(p["matched"], 1.0),
            "perception_vel_err": p["vel_err_sum"] / max(p["matched"], 1.0),
            "perception_missed": p["missed"] / max(p["steps"], 1.0),
            "perception_false_tracks": p["false_tracks"] / max(p["steps"], 1.0),
        })
    return metrics