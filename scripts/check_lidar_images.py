"""Checks for CNN images built from the LiDAR instead of the true human state.  # [LIDAR-IMG]

model.image_source:
  truth         true human discs (old behaviour)
  lidar_scan    this step's LiDAR hits (raw points, no tracker), needs model.geometry=lidar
  lidar_tracks  tracker estimates drawn as discs, needs model.geometry=lidar or tracked_truth

Run from the repo root:  python scripts/check_lidar_images.py [--out lidar_images.png]
Each line prints PASS/FAIL; the script exits non-zero if anything fails. It also saves a picture with the
three image sources side by side on the same states.
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jax

jax.config.update("jax_enable_x64", True)  # same as the trainer: catches float64 leaks
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("add", lambda *v: sum(v), replace=True)
OmegaConf.register_new_resolver("mul", lambda *v: math.prod(v), replace=True)

from env import jax_image_renderer as R
from env import jax_lidar as L
from env import jax_tracker as T
from env.jax_social_nav import config_from_omegaconf, reset_env, step_env

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="lidar_images.png")
args = ap.parse_args()

failed = []


def ok(name, cond, extra=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        failed.append(name)


def compose_cfg(*overrides):
    with initialize_config_dir(config_dir=os.path.abspath("config"), version_base=None):
        return compose(config_name="config", overrides=["model=diff_cbf_cnn", *overrides])


cfg = compose_cfg("model.geometry=lidar", "model.image_source=lidar_scan",
                  "model.lidar.range_noise_std=0.02", "model.lidar.dropout_prob=0.01")
env_cfg = config_from_omegaconf(cfg)
rc = R.render_config_from_omegaconf(cfg.model.render)
res = R.meters_per_pixel(rc)
geo_scan = T.geometry_from_omegaconf(cfg.model, env_cfg)
geo_trk = geo_scan._replace(image_source="lidar_tracks")
geo_truth = geo_scan._replace(image_source="truth")
HR = float(env_cfg.human_radius)
print(f"render: {rc.image_size} px, half extent {rc.half_extent} m, {res:.3f} m/px, view {rc.view}, "
      f"scan point radius {rc.scan_point_radius_px} px | lidar {geo_scan.lidar.num_beams} beams")

# ---- 1. config validation
ok("config: geometry=lidar + image_source=lidar_scan", geo_scan is not None and geo_scan.image_source == "lidar_scan")
ok("config: old configs default to image_source=truth",
   T.geometry_from_omegaconf(compose_cfg("model.geometry=lidar").model, env_cfg).image_source == "truth")
ok("config: tracked_truth + lidar_tracks allowed",
   T.geometry_from_omegaconf(compose_cfg("model.geometry=tracked_truth", "model.image_source=lidar_tracks").model,
                             env_cfg).image_source == "lidar_tracks")
for bad in (["model.image_source=lidar_scan"], ["model.image_source=lidar_tracks"],
            ["model.geometry=tracked_truth", "model.image_source=lidar_scan"],
            ["model.geometry=lidar", "model.image_source=scan"]):
    try:
        T.geometry_from_omegaconf(compose_cfg(*bad).model, env_cfg)
        ok(f"config rejects {bad}", False)
    except ValueError:
        ok(f"config rejects {bad}", True)

# ---- 2. one point: pixel mapping matches _pixel_grid, soft-disc profile, no wrap-around at the border
grid = np.asarray(R._pixel_grid(rc))
r0, c0 = 30, 50
img = np.asarray(R._splat_points(rc, jnp.asarray(grid[r0, c0])[None], jnp.ones((1,), bool)))
ok("point at a pixel centre lights that pixel fully", abs(img[r0, c0] - 1.0) < 1e-6)
ok("4-neighbours get 0.5 (radius 1 px)", np.allclose([img[r0 + 1, c0], img[r0 - 1, c0], img[r0, c0 + 1], img[r0, c0 - 1]], 0.5)
   if rc.scan_point_radius_px == 1.0 else True)
ok("nothing beyond the disc", np.count_nonzero(img) <= (2 * math.ceil(rc.scan_point_radius_px) + 1) ** 2)
edge = jnp.asarray([[-rc.half_extent - 0.3 * res, 0.0], [rc.half_extent + 5.0, 0.0], [0.0, -50.0]], jnp.float32)
img = np.asarray(R._splat_points(rc, edge, jnp.ones((3,), bool)))
s = rc.image_size
ok("points off the window: nothing lit on the opposite border", img[:, s - 2:].max() == 0 and img[:2].max() == 0,
   f"(left-border column max {img[:, 0].max():.2f})")
ok("invalid points are not drawn", np.asarray(R._splat_points(rc, edge, jnp.zeros((3,), bool))).max() == 0)

# ---- 3. synthetic scene: hits sit on the visible side of each circle
lcfg0 = geo_scan.lidar._replace(range_noise_std=0.0, dropout_prob=0.0)
robot_xy = jnp.asarray([[0.0, 0.0]], jnp.float32)
theta = jnp.asarray([0.6], jnp.float32)
humans = jnp.asarray([[[2.0, 1.0], [-1.5, 2.5], [0.5, -3.0], [3.5, 1.75], [9.0, 9.0]]], jnp.float32)  # [3] behind [0]
H = humans.shape[1]
scan = L.simulate_scan(lcfg0, robot_xy, theta, humans, jnp.full((1, H), HR, jnp.float32), jnp.ones((1, H), jnp.float32))
st0 = reset_env(env_cfg, jax.random.PRNGKey(0), 1)
st0 = st0._replace(robot_state=st0.robot_state.at[:, 0:2].set(robot_xy).at[:, 2].set(theta))
img_scan = np.asarray(R.render_scan_frame(env_cfg, st0, rc, scan.ranges, scan.valid, L.beam_angles(lcfg0), scan.points))[0]
lit = img_scan[..., R.HUMAN_CH] >= 128
# view (u, v) -> world: undo _to_view (u = -y_b, v = x_b)
c, s_ = math.cos(float(theta[0])), math.sin(float(theta[0]))
gv = grid.reshape(-1, 2)
x_b, y_b = gv[:, 1], -gv[:, 0]
world = np.stack([c * x_b - s_ * y_b, s_ * x_b + c * y_b], -1) + np.asarray(robot_xy[0])
d_centres = np.linalg.norm(world[:, None, :] - np.asarray(humans[0])[None], axis=-1)  # (HW, H)
d_near = d_centres.min(1).reshape(s, s)
band = rc.scan_point_radius_px * res + 0.75 * res
ok("every lit pixel is within one pixel of a human outline", np.all(np.abs(d_near[lit] - HR) < band),
   f"({lit.sum()} lit, worst |d - R| {np.abs(d_near[lit] - HR).max():.3f} m, allowed {band:.3f})")
nearest = d_centres.argmin(1).reshape(s, s)
rng_pix = np.linalg.norm(world - np.asarray(robot_xy[0]), axis=-1).reshape(s, s)
rng_ctr = np.linalg.norm(np.asarray(humans[0]) - np.asarray(robot_xy[0]), axis=-1)
ok("hits are on the side facing the sensor", np.all(rng_pix[lit] < rng_ctr[nearest[lit]] + 0.75 * res))
ok("occluded human [3] is not drawn", not np.any(lit & (nearest == 3)))
ok("robot and goal channels equal the truth image",
   np.array_equal(img_scan[..., :2], np.asarray(R.render_policy_frame(env_cfg, st0, rc))[0, ..., :2]))
# the egocentric path uses only range + beam angle; the world points give the same picture
pts_v = R._to_view(scan.points[0], robot_xy[0], theta[0], None, rc)
via_pose = np.asarray(R._splat_points(rc, pts_v, scan.valid[0]))
diff = np.abs(img_scan[..., R.HUMAN_CH] / 255.0 - via_pose)
ok("range+angle image equals the image from world points and pose", diff.max() < 0.02, f"(max diff {diff.max():.4f})")

# ---- 4. real rollouts: no ground truth in the lidar images; scan pixels lie on true humans
B, STEPS = 16, 40
key = jax.random.PRNGKey(3)
state = reset_env(env_cfg, key, B)
hist, tracker, scan = T.init_lidar_obs_history(env_cfg, geo_scan, state, 3, key, return_scan=True)


def go_to_goal(st):
    d = st.goal_pos - st.robot_state[:, 0:2]
    err = jnp.arctan2(d[:, 1], d[:, 0]) - st.robot_state[:, 2]
    err = jnp.arctan2(jnp.sin(err), jnp.cos(err))
    return jnp.stack([jnp.full((st.robot_state.shape[0],), 0.8), jnp.clip(2.0 * err, -1.5, 1.5)], -1).astype(jnp.float32)


@jax.jit
def env_step(st, tr, k):
    k1, k2 = jax.random.split(k)
    nxt, _r, done, _m = step_env(env_cfg, st, go_to_goal(st), k1)
    nxt = jax.tree_util.tree_map(lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)) > 0.5, a, b),
                                 reset_env(env_cfg, k2, st.robot_state.shape[0]), nxt)
    _f, tr, sc = T.lidar_frame_step(env_cfg, geo_scan, tr, nxt, k1, done > 0.5, return_scan=True)
    return nxt, tr, sc


band_noisy = band + 4 * geo_scan.lidar.range_noise_std
gx_b, gy_b = grid.reshape(-1, 2)[:, 1], -grid.reshape(-1, 2)[:, 0]  # view (u, v) -> robot frame


def outline_err(st):
    """(B, H, W): | distance from each pixel centre to the nearest active true human centre - its radius |"""
    th = np.asarray(st.robot_state[:, 2])[:, None]
    c, s_ = np.cos(th), np.sin(th)
    w = np.stack([c * gx_b - s_ * gy_b, s_ * gx_b + c * gy_b], -1) + np.asarray(st.robot_state[:, None, 0:2])
    d = np.linalg.norm(w[:, :, None, :] - np.asarray(st.human_positions)[:, None], axis=-1)
    d = np.abs(d - np.asarray(st.human_radii)[:, None]) + np.where(np.asarray(st.human_mask)[:, None] > 0.5, 0, np.inf)
    return d.min(-1).reshape(st.robot_state.shape[0], s, s)


images = jax.jit(lambda st, tr, sc: tuple(T.policy_image(env_cfg, rc, g, st, tr, sc)
                                          for g in (geo_truth, geo_scan, geo_trk)))
leak_ok, contain, iou, snaps = True, [], [], []
for t in range(STEPS):
    key, k = jax.random.split(key)
    state, tracker, scan = env_step(state, tracker, k)
    im_truth, im_scan, im_trk = (np.asarray(x) for x in images(state, tracker, scan))
    # leak test: move every true human, flip masks, change radii -> lidar images must not change
    kk = jax.random.fold_in(k, 7)
    fake = state._replace(
        human_positions=state.human_positions + jax.random.uniform(kk, state.human_positions.shape, minval=-3, maxval=3),
        human_mask=1.0 - state.human_mask, human_radii=state.human_radii * 2.0,
        human_vels=state.human_vels + 1.0)
    _t, f_scan, f_trk = (np.asarray(x) for x in images(fake, tracker, scan))
    leak_ok &= np.array_equal(f_scan, im_scan) and np.array_equal(f_trk, im_trk)
    # every lit scan pixel lies on a true human outline (distance measured in metres, not against the truth
    # raster: a hit just outside the window lights the border pixel, where the true disc has no pixel)
    ls = im_scan[..., R.HUMAN_CH] >= 128
    if ls.sum():
        contain.append(np.mean(outline_err(state)[ls] < band_noisy))
    if t >= 10:  # tracks have settled
        a, b = im_trk[..., R.HUMAN_CH] >= 128, im_truth[..., R.HUMAN_CH] >= 128
        iou.append((a & b).sum() / max((a | b).sum(), 1))
    if t in (STEPS // 2, STEPS - 1):
        snaps.append((t, im_truth, im_scan, im_trk))
ok("lidar_scan / lidar_tracks images ignore every true human field (positions, mask, radius, velocity)", leak_ok)
ok("lit scan pixels lie on true human outlines (noisy scan)", min(contain) > 0.999,
   f"(worst step {min(contain):.4f}, allowed |d - R| {band_noisy:.3f} m)")
ok("tracked discs overlap the true discs", np.mean(iou) > 0.5,
   f"(IoU {np.mean(iou):.2f}; below 1 because of occlusion, coasting tracks and estimate error)")
ok("lidar images are uint8 with the same shape as truth images",
   im_scan.dtype == np.uint8 and im_scan.shape == im_truth.shape == im_trk.shape)

# ---- 5. render cost (CPU here; relative numbers matter)
for name, g in (("truth", geo_truth), ("lidar_scan", geo_scan), ("lidar_tracks", geo_trk)):
    f = jax.jit(lambda st, tr, sc, g=g: T.policy_image(env_cfg, rc, g, st, tr, sc))
    f(state, tracker, scan).block_until_ready()
    t0 = time.time()
    for _ in range(5):
        f(state, tracker, scan).block_until_ready()
    print(f"       render {name:12s} {(time.time() - t0) / 5 * 1e3:6.1f} ms for {B} envs")

# ---- 6. trainer path: rollout collector + PPO update + eval with image_source=lidar_scan
from model import get_jax_model_module
from trainer.jax_ppo_core import _trainable_params, brax_ppo_loss, compute_brax_gae
from trainer.jax_ppo_eval import evaluate_jax_env
from trainer.jax_ppo_rollout import make_rollout_collector

model = get_jax_model_module(cfg.model)
hp = model.hparams_from_config(cfg.model, cfg.model.critic, act_dim=2)
v_max, w_max = float(cfg.robot.v_max), float(cfg.robot.omega_max)
low, high = np.array([-v_max, -w_max], np.float32), np.array([v_max, w_max], np.float32)
params = model.init_params_from_config(jax.random.PRNGKey(0), cfg.model, cfg.model.critic, 2, low, high)
ENVS = 8
st = reset_env(env_cfg, jax.random.PRNGKey(11), ENVS)
h0, tr0, sc0 = T.init_lidar_obs_history(env_cfg, geo_scan, st, hp.history_len, jax.random.PRNGKey(11), return_scan=True)
img0 = R.init_image_history(T.policy_image(env_cfg, rc, geo_scan, st, tr0, sc0), hp.image_history_len)
env_state = (st, h0, img0, tr0, jnp.zeros((ENVS,), jnp.float32))
collect = make_rollout_collector(model, use_qp=True, render_cfg=rc, geometry=geo_scan)
batch, nes, _ = jax.jit(lambda p, es, k: collect(p, hp, env_cfg, es, k, 24))(params, env_state, jax.random.PRNGKey(12))
last = np.asarray(nes[2][:, -1])
truth_last = np.asarray(R.render_policy_frame(env_cfg, nes[0], rc))
ok("rollout images: robot/goal as truth, humans are scan points",
   np.array_equal(last[..., :2], truth_last[..., :2]) and not np.array_equal(last, truth_last))
adv, ret = compute_brax_gae(batch["rew"], batch["val"], batch["done"], batch["next_value"], gamma=0.99, lam=0.98)
ub = {"obs": batch["obs"].astype(jnp.float32), "img": batch["img"], "act": batch["act"], "policy_act": batch["policy_act"],
      "logp": batch["logp"], "values": batch["val"].reshape(-1), "advantages": adv, "returns": ret,
      "qp_obs": batch["qp_obs"].astype(jnp.float32), "qp_topk_ids": batch["qp_topk_ids"].astype(jnp.int32)}
grads = jax.grad(lambda tp: brax_ppo_loss(tp, params, hp, ub, 0.2, 0.01, 0.5, 0.0, True, model.get_action_and_value)[0])(
    _trainable_params(params))
ok("PPO gradients finite with LiDAR images", all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(grads)))
kw = dict(episodes=1, seeds=(100, 200), policy_action_mean_fn=model.policy_action_mean,
          policy_action_to_env_action_fn=model.policy_action_to_env_action, render_cfg=rc,
          image_history_len=hp.image_history_len)
for g in (geo_scan, geo_trk):
    m = evaluate_jax_env(params, hp, env_cfg, geometry=g, **kw)
    ok(f"eval runs with image_source={g.image_source}", np.isfinite(m["success_rate"]) and "perception_pos_err" in m)

# ---- 7. picture: same states, three image sources (white background, blue robot, green goal, red humans)
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rgb(im):
        a = im.astype(np.float32) / 255.0
        out = np.ones(a.shape[:2] + (3,), np.float32)
        for ch, col in ((R.HUMAN_CH, (0.84, 0.15, 0.16)), (R.GOAL_CH, (0.17, 0.63, 0.17)), (R.ROBOT_CH, (0.12, 0.47, 0.71))):
            out = out * (1 - a[..., ch:ch + 1]) + a[..., ch:ch + 1] * np.asarray(col)
        return out

    envs = [0, 1, 2]
    fig, axes = plt.subplots(len(snaps) * len(envs), 3, figsize=(7.5, 2.6 * len(snaps) * len(envs)))
    for i, (t, a, b, c) in enumerate(snaps):
        for j, e in enumerate(envs):
            row = i * len(envs) + j
            for col, (im, title) in enumerate(((a, "truth"), (b, "lidar_scan"), (c, "lidar_tracks"))):
                ax = axes[row, col]
                ax.imshow(rgb(im[e]), interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if row == 0:
                    ax.set_title(title, fontsize=10)
            axes[row, 0].set_ylabel(f"env {e}, step {t}", fontsize=8)
    fig.suptitle(f"CNN input (newest frame), {rc.image_size}px, {2 * rc.half_extent:.0f} m window, heading up", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")
except ImportError:
    print("matplotlib missing: picture skipped")

print("\nALL PASS" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)