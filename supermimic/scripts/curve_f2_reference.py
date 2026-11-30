"""Map a straight periodic G1 reference onto a circular path."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from scipy.spatial.transform import Rotation

from supermimic.stance_bridge import StanceBridge


def curve_cycle(source: Path, yaw_rate: float, waist_pitch_offset: float = 0.0) -> dict:
  with np.load(source, allow_pickle=False) as raw:
    clip = dict(raw)
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  names = tuple(model.joint(i).name for i in range(1, model.njnt))
  if tuple(clip["joint_names"].tolist()) != names:
    raise ValueError("Use the MuJoCo G1 joint order.")
  dt = float(clip["dt"])
  period = int(clip["period_steps"])
  q, qd, p, quat, feet = (
    clip[name].astype(float)
    for name in (
      "joint_pos",
      "joint_vel",
      "root_pos_w",
      "root_quat_w",
      "foot_position_w_m",
    )
  )
  if not 1 < period < len(q) or not np.isclose(dt, 0.02):
    raise ValueError("Use a repeated 50 Hz walking reference.")
  length = np.linalg.norm(p[period, :2] - p[0, :2])
  if length < 0.16:
    raise ValueError("The source periodically advances along a straight line.")
  tangent = (p[period, :2] - p[0, :2]) / length
  axes = np.stack((tangent, (-tangent[1], tangent[0])), axis=1)
  radius = length / (period * dt * yaw_rate)
  origin = p[0, :2]

  def position_map(original):
    coordinates = (original[..., :2] - origin) @ axes
    s, y = coordinates[..., 0], coordinates[..., 1]
    theta = s / radius
    local = np.stack(
      ((radius - y) * np.sin(theta), radius * (1 - np.cos(theta)) + y * np.cos(theta)),
      axis=-1,
    )
    curved = original.copy()
    curved[..., :2] = origin + local @ axes.T
    return curved, theta, y

  root, theta, lateral = position_map(p)
  target_feet, foot_theta, _ = position_map(feet)
  turn = Rotation.from_euler("z", theta[:, None])
  curved_quat = (turn * Rotation.from_quat(quat[:, [1, 2, 3, 0]])).as_quat()[
    :, [3, 0, 1, 2]
  ]
  sites = torch.tensor([model.site(f"{side}_foot").id for side in ("left", "right")])
  legs = tuple(
    i
    for i, name in enumerate(names)
    if any(k in name for k in ("hip", "knee", "ankle"))
  )
  bridge = StanceBridge(
    model,
    torch.arange(7),
    torch.as_tensor(model.jnt_qposadr[1:].copy()),
    legs,
    sites,
    torch.as_tensor(q[0]),
    dt,
    0.4,
  )
  site_ids = sites.numpy()
  changes = np.zeros_like(q[:period])
  for i in range(period):
    joints = q[i].copy()
    bridge._update(joints, p[i], quat[i])
    previous = bridge.data.site_xmat[site_ids].reshape(2, 3, 3).copy()
    foot_pose = Rotation.from_euler("z", foot_theta[i, :, None]).as_matrix() @ previous
    if not bridge._project(joints, root[i], curved_quat[i], target_feet[i], foot_pose):
      raise ValueError(f"The curved foot targets are unreachable at frame {i}.")
    changes[i] = joints - q[i]
  if np.max(abs(changes)) > 0.4:
    raise ValueError("The curve requires more than 0.4 rad of leg correction.")
  phase = np.arange(len(q)) % period
  changes_rate = (np.roll(changes, -1, axis=0) - np.roll(changes, 1, axis=0)) / (2 * dt)
  uncurved_vel = clip["root_lin_vel_w"].astype(float)
  local = uncurved_vel[:, :2] @ axes
  forward_rate = local[:, 0].copy()
  local[:, 0] *= 1 - lateral / radius
  uncurved_vel[:, :2] = local @ axes.T
  angular = turn.apply(clip["root_ang_vel_w"])
  angular[:, 2] += forward_rate / radius
  q += changes[phase]
  qd += changes_rate[phase]
  if waist_pitch_offset:
    waist_name = "waist_pitch_joint"
    i = names.index(waist_name)
    q[:, i] += waist_pitch_offset
    lower, upper = model.joint(waist_name).range
    clipped = (q[:, i] < lower) | (q[:, i] > upper)
    q[:, i] = np.clip(q[:, i], lower, upper)
    qd[clipped, i] = 0.0
  return {
    "joint_names": names,
    "joint_pos": q.astype(np.float32),
    "joint_vel": qd.astype(np.float32),
    "root_pos_w": root.astype(np.float32),
    "root_quat_w": curved_quat.astype(np.float32),
    "root_lin_vel_w": turn.apply(uncurved_vel).astype(np.float32),
    "root_ang_vel_w": angular.astype(np.float32),
    "period_steps": period,
    "turn_yaw_rate": yaw_rate,
    "waist_pitch_offset_rad": waist_pitch_offset,
    "source": str(source),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--yaw-rate", type=float, required=True)
  parser.add_argument("--waist-pitch-offset", type=float, default=0.0)
  args = parser.parse_args()
  if not 0.0 < abs(args.yaw_rate) <= 0.6:
    parser.error("Choose a finite nonzero yaw rate up to 0.6 rad/s.")
  if not -0.20 <= args.waist_pitch_offset <= 0.20:
    parser.error("Choose a waist pitch offset between −0.20 and 0.20 rad.")
  motion = curve_cycle(args.source, args.yaw_rate, args.waist_pitch_offset)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("xb") as stream:
    np.savez_compressed(stream, **motion)


if __name__ == "__main__":
  main()
