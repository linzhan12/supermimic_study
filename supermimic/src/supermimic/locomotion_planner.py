"""Rolling whole-body references for the existing SuperMimic motion tracker."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)

from supermimic.representations import (
  GOAL_FRAME_STRIDE,
  NUM_GOAL_FRAMES,
  assemble_anchor_window,
)

Mode = Literal["stand", "start", "walk", "stop"]
PREVIEW_STEPS = (NUM_GOAL_FRAMES - 1) * GOAL_FRAME_STRIDE + 1


def heading_twist(
  quat: torch.Tensor, linear: torch.Tensor, angular: torch.Tensor
) -> torch.Tensor:
  planar = quat_apply_inverse(yaw_quat(quat), linear)[..., :2]
  return torch.cat((planar, angular[..., 2:3]), dim=-1)


@dataclass(frozen=True)
class ReferenceWindow:
  q: torch.Tensor
  qd: torch.Tensor
  p: torch.Tensor
  quat: torch.Tensor
  feet: torch.Tensor
  contact: torch.Tensor

  def take(self, index: torch.Tensor | slice) -> "ReferenceWindow":
    return ReferenceWindow(
      self.q[index],
      self.qd[index],
      self.p[index],
      self.quat[index],
      self.feet[index],
      self.contact[index],
    )

  def hold_after(self, start: int, length: int) -> "ReferenceWindow":
    """After the last sample, hold the pose and keep its velocity zero."""
    index = torch.arange(start, start + length, device=self.q.device)
    stopped = index >= len(self.q)
    window = self.take(index.clamp(max=len(self.q) - 1))
    return ReferenceWindow(
      window.q,
      window.qd.masked_fill(stopped[..., None], 0),
      window.p,
      window.quat,
      window.feet,
      window.contact,
    )

  def actor_goal(
    self,
    steps: torch.Tensor,
    aux: torch.Tensor,
    *,
    yaw_rate: float = 0.0,
    heading_strength: float = 0.0,
    dt: float = 0.02,
    heading_anchor: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Use the original 10-frame layout with relative root orientation."""
    offsets = GOAL_FRAME_STRIDE * torch.arange(NUM_GOAL_FRAMES, device=self.q.device)
    index = steps[..., None] + offsets
    return reference_actor_goal(
      self.q[index],
      self.qd[index],
      self.p[index],
      self.quat[index],
      aux,
      offsets,
      yaw_rate=yaw_rate,
      heading_strength=heading_strength,
      dt=dt,
      heading_anchor=heading_anchor,
    )


def reference_actor_goal(
  q: torch.Tensor,
  qd: torch.Tensor,
  p: torch.Tensor,
  orientation_w: torch.Tensor,
  aux: torch.Tensor,
  offsets: torch.Tensor,
  *,
  yaw_rate: float | torch.Tensor,
  heading_strength: float | torch.Tensor,
  dt: float,
  heading_anchor: torch.Tensor | None = None,
  heading_lock: torch.Tensor | None = None,
) -> torch.Tensor:
  """Assemble motion goals for single previews or independently sampled batches."""
  guided = (
    heading_anchor is not None
    or isinstance(yaw_rate, torch.Tensor)
    or abs(yaw_rate) > 0.16
  )
  if guided and (isinstance(heading_strength, torch.Tensor) or heading_strength):
    # The correction is applied in yaw while preserving full-body joint targets.
    advance = (offsets * dt + 0.12) * (0.5 * yaw_rate)
    zero = torch.zeros_like(advance)
    increment = torch.stack((advance.cos(), zero, zero, advance.sin()), dim=-1)
    current_heading = yaw_quat(aux[:, 3:])
    anchor = current_heading if heading_anchor is None else heading_anchor
    if heading_lock is not None:
      anchor = torch.where(heading_lock[:, None], anchor, current_heading)
    anchor = anchor[:, None].expand_as(orientation_w)
    ideal = quat_mul(anchor, increment.expand_as(orientation_w))
    delta = quat_mul(ideal, quat_conjugate(yaw_quat(orientation_w.contiguous())))
    angle = 2 * torch.atan2(delta[..., 3], delta[..., 0])
    bounded = torch.atan2(angle.sin(), angle.cos()).clamp(-0.24, 0.24)
    half = 0.5 * heading_strength * bounded
    zero = torch.zeros_like(half)
    correction = torch.stack((half.cos(), zero, zero, half.sin()), dim=-1)
    steered = quat_mul(correction, orientation_w)
    if isinstance(yaw_rate, torch.Tensor):
      active = yaw_rate.abs() > 0.16
      if heading_lock is not None:
        active = active | heading_lock[:, None]
      orientation_w = torch.where(active[..., None], steered, orientation_w)
    else:
      orientation_w = steered
  _, orientation = assemble_anchor_window(aux[..., :3], aux[..., 3:], p, orientation_w)
  content = torch.cat((q, qd), dim=-1).flatten(start_dim=1)
  return torch.cat((content, orientation), dim=-1)


@dataclass(frozen=True)
class ReferenceClip:
  name: str
  mode: Mode
  frames: ReferenceWindow
  twist: torch.Tensor
  mean_tracking_bias: torch.Tensor
  period_steps: int = 0
  exit_twist: torch.Tensor | None = None
  lateral_reference_speed: float | None = None

  @classmethod
  def load(
    cls, path: Path, names: tuple[str, ...], device: str, dt: float
  ) -> "ReferenceClip":
    with np.load(path, allow_pickle=False) as data:
      if tuple(data["joint_names"].tolist()) != names or not np.isclose(data["dt"], dt):
        raise ValueError(f"{path}: unexpected G1 joint order or control interval.")
      mode = str(data["mode"].item())
      if mode not in ("stand", "start", "walk", "stop"):
        raise ValueError(f"{path}: invalid reference mode {mode!r}.")
      arrays = {
        field: torch.tensor(data[field], dtype=torch.float32, device=device)
        for field in (
          "joint_pos",
          "joint_vel",
          "root_pos_w",
          "root_quat_w",
          "foot_position_w_m",
          "root_lin_vel_w",
          "root_ang_vel_w",
          "mean_tracking_bias",
        )
      }
      contact = torch.tensor(data["foot_contact"], dtype=torch.bool, device=device)
      period = int(data["period_steps"]) if "period_steps" in data else 0
      exit_twist = (
        torch.as_tensor(data["exit_twist"], device=device, dtype=torch.float32)
        if "exit_twist" in data
        else None
      )
      lateral_speed = (
        float(data["lateral_reference_speed"].item())
        if "lateral_reference_speed" in data
        else None
      )
    frames = ReferenceWindow(
      arrays["joint_pos"],
      arrays["joint_vel"],
      arrays["root_pos_w"],
      arrays["root_quat_w"],
      arrays["foot_position_w_m"],
      contact,
    )
    count = len(frames.q)
    joints = len(names)
    if (
      count < PREVIEW_STEPS
      or frames.q.shape != (count, joints)
      or frames.qd.shape != (count, joints)
      or frames.p.shape != (count, 3)
      or frames.quat.shape != (count, 4)
      or frames.feet.shape != (count, 2, 3)
      or frames.contact.shape != (count, 2)
      or arrays["root_lin_vel_w"].shape != (count, 3)
      or arrays["root_ang_vel_w"].shape != (count, 3)
      or arrays["mean_tracking_bias"].shape != (3,)
      or not 0 <= period <= count - PREVIEW_STEPS
      or not all(torch.isfinite(a).all() for a in arrays.values())
      or (
        exit_twist is not None
        and (exit_twist.shape != (3,) or not torch.isfinite(exit_twist).all())
      )
      or (
        lateral_speed is not None
        and (
          mode != "walk"
          or not period
          or not isfinite(lateral_speed)
          or lateral_speed == 0
        )
      )
    ):
      raise ValueError(f"{path}: invalid or incomplete motion reference.")
    twist = heading_twist(
      frames.quat, arrays["root_lin_vel_w"], arrays["root_ang_vel_w"]
    )
    return cls(
      path.stem,
      mode,
      frames,
      twist,
      arrays["mean_tracking_bias"],
      period,
      exit_twist,
      lateral_speed,
    )


@dataclass(frozen=True)
class _Candidate:
  clip: ReferenceClip
  frame: int
  cost: float
  pace_error: float
  split_start: bool


class LocomotionPlanner:
  """Choose a reference at compatible support states, then track a committed prefix.

  An optional score adds the learned tracker's predicted closed-loop error to the
  kinematic ranking. That score never replaces the geometric eligibility check.
  """

  def __init__(
    self,
    clips: list[ReferenceClip],
    initial: ReferenceWindow,
    dt: float,
    *,
    trackability_weight: float = 0.0,
    strict_contact: bool = True,
    prediction_steps: int = 10,
    pace_margin: float | None = None,
    stop_double_support_pose: float | None = None,
    start_legs: tuple[int, ...] = (),
    start_upper_blend: float = 0.32,
    directional_selection: bool = False,
    direct_steering_start: bool = False,
    candidate_entries: int = 1,
    start_search_time: float | None = None,
    restart_from_rest: bool = False,
    axial_cycle_ranking: bool = False,
    refresh_contact_stand: bool = False,
    release_support_handoff: bool = False,
    steering_split_seam: bool = False,
    preserve_axial_phase: bool = False,
    rank_contact_seam: bool = False,
    contact_launch_axial: bool = False,
    early_steering_handoff: bool = False,
    low_pace_clips: list[ReferenceClip] | None = None,
    low_pace_cutoff: float = 0.27,
  ) -> None:
    if not any(clip.mode == "walk" for clip in clips):
      raise ValueError("The reference bank requires at least one walking clip.")
    self.clips = clips
    self.low_pace_clips = low_pace_clips
    self.low_pace_cutoff = low_pace_cutoff
    self.low_pace_active = False
    self.dt = dt
    self.replan_steps = max(1, round(0.10 / dt))
    self.blend_steps = max(3, round(0.16 / dt))
    self.start_legs = start_legs
    self.start_blend_steps = max(self.blend_steps, round(start_upper_blend / dt))
    self.directional_selection = directional_selection
    self.direct_steering_start = direct_steering_start
    self.candidate_entries = candidate_entries
    self.start_search_time = start_search_time
    self.restart_from_rest = restart_from_rest
    self.axial_cycle_ranking = axial_cycle_ranking
    self.refresh_contact_stand = refresh_contact_stand
    self.release_support_handoff = release_support_handoff
    self.steering_split_seam = steering_split_seam
    self.preserve_axial_phase = preserve_axial_phase
    self.rank_contact_seam = rank_contact_seam
    self.contact_launch_axial = contact_launch_axial
    self.early_steering_handoff = early_steering_handoff
    self.generated_stop = False
    self.settled_contact_stand = False
    self.committed_steps = self.blend_steps
    self.clip_direction = self._walk_directions(clips)
    self.low_clip_direction = self._walk_directions(low_pace_clips or [])
    self.preview_length = PREVIEW_STEPS + max(
      self.replan_steps + self.blend_steps + 2, prediction_steps
    )
    self.weight = trackability_weight
    self.strict_contact = strict_contact
    self.pace_margin = pace_margin
    self.stop_double_support_pose = stop_double_support_pose
    self.plan = initial.hold_after(0, self.preview_length)
    self.clip: ReferenceClip | None = None
    self.frame = 0
    self.offset = 0
    self.filtered_command = initial.p.new_zeros(3)
    self.mode: Mode = "stand"
    self.last_costs: list[dict] = []
    self.active_direction: tuple[int, int] | None = None

  def preview(self) -> ReferenceWindow:
    return self.plan.hold_after(self.offset, PREVIEW_STEPS)

  def advance(self) -> None:
    self.offset += 1

  def update(
    self,
    command: torch.Tensor,
    observed_contact: torch.Tensor,
    score_prediction: Callable[[list[ReferenceWindow]], torch.Tensor] | None = None,
    *,
    stop_fallback: Callable[[], ReferenceWindow | None] | None = None,
    capture_stop: Callable[[], ReferenceWindow | None] | None = None,
    observed_twist: torch.Tensor | None = None,
    contact_launch: Callable[[], list[tuple[str, ReferenceWindow]]] | None = None,
    measured_steering_anchor: ReferenceWindow | None = None,
    measured_start_exit: ReferenceWindow | None = None,
    project_seam: Callable[[ReferenceWindow], ReferenceWindow] | None = None,
    cycle_ingress_anchor: ReferenceWindow | None = None,
    rank_cycle_ingress: bool = True,
    split_cycle_ingress: bool = False,
    outside_cycle_ingress: bool = False,
  ) -> None:
    command_rate = command.new_tensor((0.7, 0.6, 1.8))
    self.filtered_command += (command - self.filtered_command).clamp(
      -command_rate * self.dt, command_rate * self.dt
    )
    self.low_pace_active = (
      self.low_pace_clips is not None
      and 0.025 < float(command[0]) < self.low_pace_cutoff
      and bool(command[1:].abs().max() < 0.025)
    )
    if self.offset % self.replan_steps:
      return
    exiting_start = self.mode == "start"
    moving = bool(command.abs().max() > 0.025)
    direction = (
      self._direction(command)
      if self.directional_selection or self.restart_from_rest
      else None
    )
    source_frame = self.frame + self.offset
    active = self.clip
    measured_rest = (
      observed_twist is not None
      and bool(observed_contact.all())
      and bool(observed_twist[:2].norm() < 0.08)
      and abs(float(observed_twist[2])) < 0.15
    )
    if (
      cycle_ingress_anchor is not None
      and direction in ((-1, 0), (1, 0))
      and bool(cycle_ingress_anchor.contact.any())
      and (
        self.mode == "stand"
        or (
          self.mode == "stop"
          and observed_twist is not None
          and float(observed_twist[:2].norm()) < 0.12
        )
        or (self.mode == "start" and self.offset >= self.blend_steps)
      )
    ):
      support = cycle_ingress_anchor.contact[0]
      outside = (
        int(direction[0] < 0) if outside_cycle_ingress and support.all() else None
      )
      for first_swing in (outside, None) if outside is not None else (None,):
        entries = self._candidates(
          "walk",
          support,
          direction,
          start_goal=command,
          seam=cycle_ingress_anchor,
          periodic_only=True,
          split_ingress=split_cycle_ingress,
          first_swing=first_swing,
        )
        if entries:
          break
      if entries:
        self._select(
          entries,
          "walk",
          direction,
          cycle_ingress_anchor,
          project_seam,
          score_prediction if rank_cycle_ingress else None,
          cycle_ingress=True,
        )
        return
    if active is not None and self.offset < self.committed_steps:
      return
    if (
      self.release_support_handoff
      and not moving
      and active is not None
      and active.mode == "stop"
      and self.offset * self.dt >= 0.24
      and observed_twist is not None
      and bool(observed_contact.all())
      and float(observed_twist[:2].norm()) < 0.12
      and stop_fallback is not None
    ):
      settle = stop_fallback()
      if settle is not None:
        self._commit_generated(settle, "stop", direction)
        return
    if active is None and self.mode == "stop":
      if self.offset < len(self.plan.q) - 1:
        return
      self.mode = "stand"
    if (
      active is None
      and self.mode == "start"
      and moving
      and direction == self.active_direction
      and self.offset < len(self.plan.q) - 1
    ):
      return
    if active is None and self.mode == "start" and self.offset >= len(self.plan.q) - 1:
      self.mode = "stand" if measured_rest else "walk"
    if not moving and self.mode == "stand":
      if (
        self.refresh_contact_stand
        and self.generated_stop
        and stop_fallback is not None
        and observed_twist is not None
        and bool(observed_contact.all())
      ):
        speed = float(observed_twist[:2].norm())
        self.settled_contact_stand |= speed < 0.03
        if self.settled_contact_stand and speed > 0.055:
          recovery = stop_fallback()
          if recovery is not None:
            self._commit_generated(recovery, "stop", direction)
      return
    steering_ready = False
    if (
      self.early_steering_handoff
      and moving
      and active is not None
      and active.mode == "start"
      and direction not in (None, (0, 0))
      and direction == self.active_direction
      and observed_twist is not None
      and bool(observed_contact.any())
      and self.offset * self.dt >= 0.28
    ):
      axis, minimum = (1, 0.04) if direction[0] else (2, 0.10)
      steering_ready = bool(observed_twist[axis] * command[axis].sign() >= minimum)
    # A start or stop has a task-relevant contact sequence. Finish it unless
    # the operator changes between moving and stopping, then replan immediately.
    if (
      active is not None
      and active.mode in ("start", "stop")
      and not steering_ready
      and moving == (active.mode == "start")
      and (not moving or direction == self.active_direction)
      and source_frame < len(active.frames.q) - 2
    ):
      return
    if not moving and self.mode == "stop":
      self.mode = "stand"
      self.clip = None
      return
    if moving:
      rested = (
        self.restart_from_rest
        and (self.mode == "stop" or active is None)
        and measured_rest
      )
      mode: Mode = "start" if self.mode == "stand" or rested else "walk"
    else:
      mode = "stop"
    if (
      mode == "start"
      and measured_rest
      and contact_launch is not None
      and (
        direction in ((1, 0), (-1, 0))
        or (
          self.contact_launch_axial
          and direction == (0, 0)
          and not exiting_start
          and float(command[0]) > 0.025
        )
      )
    ):
      launches = contact_launch()
      if launches:
        windows = [window for _, window in launches]
        costs = (
          score_prediction(
            [window.hold_after(0, self.preview_length) for window in windows]
          ).tolist()
          if len(windows) > 1 and score_prediction is not None and self.weight > 0
          else [0.0] * len(windows)
        )
        index = min(range(len(windows)), key=costs.__getitem__)
        self._commit_generated(windows[index], "start", direction)
        self.last_costs = [
          {"clip": name, "world_model": cost, "selected": i == index}
          for i, ((name, _), cost) in enumerate(zip(launches, costs, strict=True))
        ]
        return
    direct_start = (
      self.direct_steering_start
      and self.mode in ("stand", "stop")
      and direction not in (None, (0, 0))
      and bool(observed_contact.all())
    )
    if direct_start:
      mode = "walk"
    start_goal = (
      command if mode == "start" and self.start_search_time is not None else None
    )
    seam = (
      measured_steering_anchor
      if moving
      and (steering_ready or direction not in (None, (0, 0), self.active_direction))
      else None
    )
    if (
      exiting_start
      and mode == "walk"
      and direction in (None, (0, 0))
      and measured_start_exit is not None
    ):
      seam = measured_start_exit
    candidates = self._candidates(
      mode, observed_contact, direction, direct_start, start_goal, seam=seam
    )
    if not candidates and mode == "start":
      mode = "walk"
      candidates = self._candidates(mode, observed_contact, direction, seam=seam)
    if not candidates:
      self.last_costs = []
      if mode == "stop":
        settle = stop_fallback if bool(observed_contact.all()) else capture_stop
        if settle is not None:
          recovery = settle()
          if recovery is not None:
            self._commit_generated(recovery, "stop", direction)
      return
    self._select(
      candidates,
      mode,
      direction,
      seam,
      project_seam,
      score_prediction,
      direct_start=direct_start,
    )

  def _select(
    self,
    candidates: list[_Candidate],
    mode: Mode,
    direction: tuple[int, int] | None,
    seam: ReferenceWindow | None,
    project_seam: Callable[[ReferenceWindow], ReferenceWindow] | None,
    score_prediction: Callable[[list[ReferenceWindow]], torch.Tensor] | None,
    *,
    cycle_ingress: bool = False,
    direct_start: bool = False,
  ) -> None:
    if mode == "walk" and self.pace_margin is not None:
      smallest = min(candidate.pace_error for candidate in candidates)
      candidates = [
        candidate
        for candidate in candidates
        if candidate.pace_error <= smallest + self.pace_margin
      ]
    entry_count = self._entry_count(mode, direction)
    shortlist = max(4, 2 * entry_count + 2)
    candidates = sorted(candidates, key=lambda candidate: candidate.cost)[:shortlist]
    windows = [self._join(candidate, seam=seam) for candidate in candidates]
    projected = [False] * len(windows)
    if seam is not None and project_seam is not None:
      corrected = [project_seam(window) for window in windows]
      if self.rank_contact_seam:
        for candidate, original, projection in zip(
          candidates[:], windows[:], corrected, strict=True
        ):
          if projection is not original:
            candidates.append(candidate)
            windows.append(projection)
            projected.append(True)
      else:
        windows = corrected
    prediction = (
      score_prediction(windows).tolist()
      if score_prediction is not None and self.weight > 0
      else [0.0] * len(candidates)
    )
    total = [
      candidate.cost + self.weight * extra
      for candidate, extra in zip(candidates, prediction, strict=True)
    ]
    best = min(range(len(candidates)), key=total.__getitem__)
    self.last_costs = [
      {
        "clip": candidate.clip.name,
        "frame": candidate.frame,
        "kinematics": candidate.cost,
        "pace_error": candidate.pace_error,
        "world_model": extra,
        "selected": i == best,
        **({"projected_support": projected[i]} if self.rank_contact_seam else {}),
        **({"measured_cycle_ingress": True} if cycle_ingress else {}),
      }
      for i, (candidate, extra) in enumerate(zip(candidates, prediction, strict=True))
    ]
    choice = candidates[best]
    if seam is None and self._continues(choice):
      # This trajectory already contains the next source samples in the
      # same world frame. Restarting the blend would change the phase.
      return
    self.clip = choice.clip
    self.generated_stop = False
    self.active_direction = direction
    self.mode = choice.clip.mode
    self.frame = choice.frame
    self.plan = windows[best]
    self.offset = 0
    self.committed_steps = (
      self.start_blend_steps
      if choice.split_start
      and (seam is None or mode == "start" or direct_start or cycle_ingress)
      else self.blend_steps
    )

  def _commit_generated(
    self, plan: ReferenceWindow, mode: Mode, direction: tuple[int, int] | None
  ) -> None:
    self.plan = plan
    self.mode = mode
    self.clip = None
    self.generated_stop = mode == "stop"
    self.settled_contact_stand = False
    self.active_direction = direction
    self.last_costs = []
    self.frame = self.offset = 0

  @staticmethod
  def _direction(command: torch.Tensor) -> tuple[int, int]:
    side, turn = command[1:].tolist()
    return (
      1 if side > 0.1 else -1 if side < -0.1 else 0,
      1 if turn > 0.16 else -1 if turn < -0.16 else 0,
    )

  def _entry_count(self, mode: Mode, direction: tuple[int, int] | None) -> int:
    return (
      1
      if self.axial_cycle_ranking and mode == "walk" and direction == (0, 0)
      else self.candidate_entries
    )

  def _walk_directions(self, clips: list[ReferenceClip]) -> dict[str, tuple[int, int]]:
    if not self.directional_selection:
      return {}
    return {
      clip.name: (
        (1 if clip.lateral_reference_speed > 0 else -1, 0)
        if clip.lateral_reference_speed is not None
        else self._direction(clip.twist.mean(dim=0) + clip.mean_tracking_bias)
      )
      for clip in clips
      if clip.mode == "walk"
    }

  def _candidates(
    self,
    mode: Mode,
    observed_contact: torch.Tensor,
    direction: tuple[int, int] | None = None,
    direct_start: bool = False,
    start_goal: torch.Tensor | None = None,
    *,
    seam: ReferenceWindow | None = None,
    periodic_only: bool = False,
    split_ingress: bool = False,
    first_swing: int | None = None,
  ) -> list[_Candidate]:
    old = self.plan.hold_after(self.offset, 1) if seam is None else seam
    old_support = old.contact[0] if old.contact[0].any() else observed_contact
    continued = self.frame + self.offset
    starting = mode == "start" or direct_start
    split_steering = self.steering_split_seam and seam is not None and mode == "walk"
    split = bool(self.start_legs) and (starting or split_steering or split_ingress)
    library, directions = self.clips, self.clip_direction
    low_pace = self.low_pace_active and mode in ("start", "walk")
    if low_pace:
      assert self.low_pace_clips is not None
      library, directions = self.low_pace_clips, self.low_clip_direction
      if mode == "start":
        split = False
        start_goal = None
    keep_phase = self.preserve_axial_phase and (
      direction if direction is not None else self._direction(self.filtered_command)
    ) == (0, 0)
    choices = []
    for clip in library:
      if clip.mode != mode or (periodic_only and not clip.period_steps):
        continue
      if (
        mode == "walk"
        and self.directional_selection
        and direction is not None
        and directions[clip.name] != direction
      ):
        continue
      if mode == "start" and self.restart_from_rest and direction is not None:
        entry_direction = (
          self._direction(clip.exit_twist) if clip.exit_twist is not None else (0, 0)
        )
        if entry_direction != direction:
          continue
      frames = clip.frames
      last_entry = len(frames.q) - PREVIEW_STEPS
      entries = min(last_entry + 1, clip.period_steps or last_entry + 1)
      indices = torch.arange(entries, device=frames.q.device)
      if mode == "start":
        horizon = (
          self.start_search_time
          if self.start_search_time is not None and not low_pace
          else 0.28
        )
        indices = indices[: max(1, round(horizon / self.dt))]
      if mode == "stop":
        indices = indices[: max(1, round(0.80 / self.dt))]
      advancing = clip is self.clip and continued <= last_entry and mode == "walk"
      if advancing:
        indices = torch.tensor([continued], device=frames.q.device)
      # Match ordered support and compare stance feet relative to the pelvis.
      new_contact = frames.contact[indices]
      common = new_contact & old_support
      contact_cost = (new_contact != old_support).float().mean(dim=-1)
      observed_cost = (new_contact != observed_contact).float().mean(dim=-1)
      old_feet = self._local_feet(old.p[:1], old.quat[:1], old.feet[:1])
      clip_feet = self._local_feet(
        frames.p[indices], frames.quat[indices], frames.feet[indices]
      )
      foot_cost = (((clip_feet - old_feet).square().sum(-1)) * common).sum(-1)
      pose_cost = (frames.q[indices] - old.q[0]).square().mean(-1)
      rate_cost = (frames.qd[indices] - old.qd[0]).square().mean(-1)
      if clip.period_steps:
        pace = clip.twist[: clip.period_steps].mean(dim=0, keepdim=True)
      else:
        pace_steps = max(2, round(0.72 / self.dt))
        delay = round(0.24 / self.dt) if start_goal is not None else 0
        at = (
          indices[:, None] + delay + torch.arange(pace_steps, device=indices.device)
        ).clamp(max=len(frames.q) - 1)
        pace = clip.twist[at].mean(dim=1)
      pace = pace + clip.mean_tracking_bias
      target = self.filtered_command if start_goal is None else start_goal
      if mode == "stop":
        target = target * 0.6
      pace_cost = (
        ((pace - target) / pace.new_tensor((0.15, 0.16, 0.6))).square().sum(-1)
      )
      score = 7 * pose_cost + 0.025 * rate_cost + 1.2 * contact_cost
      score += 0.3 * observed_cost + 14 * foot_cost + 0.65 * pace_cost
      if self.strict_contact:
        # A standing pose can differ in arm posture from the recorded start.
        # Permit that difference when both feet remain in support at the join.
        double_support_start = starting & common.all(-1)
        pose_limit = torch.where(double_support_start, 0.32, 0.26)
        if split:
          if split_ingress:
            supported = common.any(-1) & (foot_cost < 0.12**2)
          elif split_steering:
            supported = common.any(-1) & (new_contact == observed_contact).all(-1)
          else:
            supported = double_support_start & observed_contact.all()
          leg_gap = frames.q[indices][:, self.start_legs] - old.q[0, self.start_legs]
          admissible = supported & (leg_gap.square().mean(-1).sqrt() < 0.18)
          pose_limit = torch.where(admissible, 0.55, pose_limit)
        if mode == "stop" and self.stop_double_support_pose is not None:
          settled_support = common.all(-1) & observed_contact.all()
          pose_limit = torch.where(
            settled_support, self.stop_double_support_pose, pose_limit
          )
        compatible = (
          common.any(-1) & (pose_cost.sqrt() < pose_limit) & (foot_cost < 0.04)
        )
        if keep_phase and advancing and seam is None:
          # The existing plan does not form a seam. A missing kinematic
          # support label cannot invalidate its next chronological frame.
          compatible |= indices == continued
        score = score.masked_fill(~compatible, torch.inf)
      if clip is self.clip:
        score = score - 0.20 * (indices == continued)
      entry_count = self._entry_count(mode, direction)
      if first_swing is not None:
        valid = self._outside_foothold(clip.frames, indices, first_swing)
        score = score.masked_fill(~valid, torch.inf)
        entry_count = max(entry_count, 3)
      for _ in range(entry_count):
        index = int(score.argmin())
        if not torch.isfinite(score[index]):
          break
        error = pace_cost.expand_as(score)[index].sqrt().item()
        choices.append(
          _Candidate(
            clip,
            int(indices[index]),
            float(score[index]),
            error,
            split,
          )
        )
        score = score.masked_fill(
          (indices - indices[index]).abs() < self.replan_steps, torch.inf
        )
    return choices

  def _outside_foothold(
    self, frames: ReferenceWindow, indices: torch.Tensor, side: int
  ) -> torch.Tensor:
    clock = torch.arange(PREVIEW_STEPS, device=indices.device)
    sample = indices[:, None] + clock
    support = frames.contact[sample]
    single = ~support & support.flip((-1,))
    stable = single.unfold(1, 3, 1).all(-1)
    swing_clock = clock[: stable.shape[1]]
    stable &= (swing_clock >= self.blend_steps)[None, :, None]
    takeoff = torch.where(stable, swing_clock[None, :, None], PREVIEW_STEPS).amin(1)
    first = takeoff[:, side]
    ready = (first < takeoff[:, 1 - side]) & (
      first <= self.blend_steps + round(0.40 / self.dt)
    )
    touchdown = support[..., side].unfold(1, 3, 1).all(-1)
    landed = touchdown & (swing_clock[None, :] >= first[:, None] + 3)
    landing = torch.where(landed, swing_clock[None, :], PREVIEW_STEPS).amin(1)
    footfall = frames.feet[indices + landing.clamp(max=PREVIEW_STEPS - 1)]
    orient = yaw_quat(frames.quat[indices])
    travel = quat_apply_inverse(orient, footfall[:, side] - frames.feet[indices, side])
    width = quat_apply_inverse(orient, footfall[:, 0] - footfall[:, 1])[:, 1]
    signed_y = (1 - 2 * side) * travel[:, 1]
    return ready & (landing < PREVIEW_STEPS) & (signed_y >= 0.025) & (width >= 0.08)

  @staticmethod
  def _local_feet(
    p: torch.Tensor, quat: torch.Tensor, feet: torch.Tensor
  ) -> torch.Tensor:
    orientation = yaw_quat(quat)[:, None, :].expand(-1, 2, -1)
    return quat_apply_inverse(orientation, feet - p[:, None, :])

  def _continues(self, candidate: _Candidate) -> bool:
    return candidate.clip is self.clip and candidate.frame == self.frame + self.offset

  def _blend(self, n: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    u = (n / steps).clamp(max=1.0)
    amount = u.pow(3) * (10 - 15 * u + 6 * u.square())
    rate = 30 * u.square() * (1 - u).square() / (steps * self.dt)
    return amount, rate

  def _join(
    self, candidate: _Candidate, *, seam: ReferenceWindow | None = None
  ) -> ReferenceWindow:
    if seam is None and self._continues(candidate):
      return self.plan.hold_after(self.offset, self.preview_length)

    split_start = candidate.split_start
    count = (self.start_blend_steps if split_start else self.blend_steps) + 1
    old = (
      self.plan.hold_after(self.offset, count)
      if seam is None
      else seam.hold_after(0, count)
    )
    remaining = len(candidate.clip.frames.q) - candidate.frame
    new = candidate.clip.frames.hold_after(
      candidate.frame, max(remaining, self.preview_length)
    )
    yaw_delta = quat_mul(yaw_quat(old.quat[:1]), quat_conjugate(yaw_quat(new.quat[:1])))
    rotation = yaw_delta.expand(len(new.q), -1)
    new_p = quat_apply(rotation, new.p)
    new_feet = quat_apply(rotation[:, None, :].expand(-1, 2, -1), new.feet)
    overlap = (old.contact[0] & new.contact[0]).nonzero().flatten()
    translation = old.p[0] - new_p[0]
    if len(overlap):
      translation = (old.feet[0, overlap] - new_feet[0, overlap]).mean(dim=0)
    # G1 reference height is part of the gait. Ground alignment only shifts XY.
    translation = translation * translation.new_tensor((1.0, 1.0, 0.0))
    new_p += translation
    new_feet += translation
    new_quat = quat_mul(rotation, new.quat)
    # Keep the baseline sampling exactly when only one whole-body blend is used.
    n = torch.linspace(0, float(count - 1), count, device=new.q.device)[:, None]
    blend, blend_rate = self._blend(n, self.blend_steps)
    joint_blend, joint_rate = blend, blend_rate
    if split_start:
      upper_blend, upper_rate = self._blend(n, self.start_blend_steps)
      joint_blend = upper_blend.expand(-1, new.q.shape[1]).clone()
      joint_rate = upper_rate.expand_as(joint_blend).clone()
      joint_blend[:, self.start_legs] = blend
      joint_rate[:, self.start_legs] = blend_rate
    delta_q = new.q[:count] - old.q
    q = torch.cat((old.q + joint_blend * delta_q, new.q[count:]))
    qd = torch.cat(
      (old.qd.lerp(new.qd[:count], joint_blend) + joint_rate * delta_q, new.qd[count:])
    )
    p = torch.cat((old.p.lerp(new_p[:count], blend), new_p[count:]))
    local_quat = new_quat[:count]
    local_quat = torch.where(
      (old.quat * local_quat).sum(-1, keepdim=True) < 0, -local_quat, local_quat
    )
    quat = torch.cat(
      (
        torch.nn.functional.normalize(old.quat.lerp(local_quat, blend), dim=-1),
        new_quat[count:],
      )
    )
    feet = torch.cat(
      (old.feet.lerp(new_feet[:count], blend[..., None]), new_feet[count:])
    )
    contact = torch.cat(
      (torch.where(blend < 0.5, old.contact, new.contact[:count]), new.contact[count:])
    )
    return ReferenceWindow(q, qd, p, quat, feet, contact)
