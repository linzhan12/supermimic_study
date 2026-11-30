"""Raise verified F2 periodic swing targets without moving their stance feet."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

from supermimic.stance_bridge import StanceBridge


def swing_profile(support: np.ndarray) -> np.ndarray:
  """Use the longest chronological airborne interval, including across the seam."""
  length = len(support)
  takeoffs = np.flatnonzero(np.roll(support, 1) & ~support)
  if not len(takeoffs):
    raise ValueError("Each leg must have a stance and swing in the reference cycle.")
  steps = np.arange(length)
  intervals = [
    (int(np.argmax(support[(start + steps) % length])), int(start))
    for start in takeoffs
  ]
  duration, start = max(intervals)
  phase = np.arange(1, duration + 1) / (duration + 1)
  weight = np.zeros(length)
  weight[(start + np.arange(duration)) % length] = 16 * phase**2 * (1 - phase) ** 2
  return weight


def lift_swing(source: Path, amount: float, foot: str = "both") -> dict:
  with np.load(source, allow_pickle=False) as payload:
    archive = dict(payload)
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  names = tuple(model.joint(i).name for i in range(1, model.njnt))
  if tuple(archive["joint_names"].tolist()) != names:
    raise ValueError("The reference must use the G1 MuJoCo joint order.")
  q = archive["joint_pos"].astype(np.float64)
  dt = float(archive["dt"])
  period = int(archive["period_steps"])
  if not 1 < period < len(q) or not np.isclose(dt, 0.02):
    raise ValueError("Use a repeated 50 Hz G1 walking reference.")
  contacts = archive["foot_contact"][:period]
  lifts = np.zeros((period, 2))
  for side, name in enumerate(("left", "right")):
    if foot in ("both", name):
      lifts[:, side] = amount * swing_profile(contacts[:, side])
  if np.any((lifts > 0.0).all(axis=1)):
    raise ValueError("The two nominated swing intervals overlap.")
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
  p, quat = archive["root_pos_w"], archive["root_quat_w"]
  indices = sites.numpy()
  delta = np.zeros_like(q[:period])
  for i in np.flatnonzero(lifts.any(axis=1)):
    joints = q[i].copy()
    bridge._update(joints, p[i], quat[i])
    destinations = bridge.data.site_xpos[indices].copy()
    destinations[:, 2] += lifts[i]
    rotations = bridge.data.site_xmat[indices].reshape(2, 3, 3).copy()
    if not bridge._project(joints, p[i], quat[i], destinations, rotations):
      raise ValueError(f"Swing projection did not converge at cycle frame {i}.")
    delta[i] = joints - q[i]
  rate = (np.roll(delta, -1, axis=0) - np.roll(delta, 1, axis=0)) / (2 * dt)
  if np.max(np.abs(delta)) > 0.35 or np.max(np.abs(rate)) > 4.0:
    raise ValueError("The projected swing exceeds the angle or rate correction limit.")
  phase = np.arange(len(q)) % period
  q += delta[phase]
  feet = archive["foot_position_w_m"].copy()
  for i in np.flatnonzero(lifts[phase].any(axis=1)):
    bridge._update(q[i], p[i], quat[i])
    feet[i] = bridge.data.site_xpos[indices]
  archive.update(
    joint_pos=q.astype(np.float32),
    joint_vel=(archive["joint_vel"] + rate[phase]).astype(np.float32),
    foot_position_w_m=feet,
    swing_lift_m=np.asarray(amount),
    swing_lift_foot=np.asarray(foot),
    swing_lift_source=np.asarray(str(source)),
  )
  return archive


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--lift-m", type=float, required=True)
  parser.add_argument("--foot", choices=("both", "left", "right"), default="both")
  args = parser.parse_args()
  if not 0.0 < args.lift_m <= 0.05:
    parser.error("Choose an extra swing lift between zero and 0.05 m.")
  motion = lift_swing(args.source, args.lift_m, args.foot)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("xb") as stream:
    np.savez_compressed(stream, **motion)


if __name__ == "__main__":
  main()
