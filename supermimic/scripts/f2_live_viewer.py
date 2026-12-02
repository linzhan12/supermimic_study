"""Display live F2 evaluation steps in the native MuJoCo window."""

from queue import Empty, SimpleQueue
from time import monotonic, sleep

import glfw
import mujoco
import mujoco.viewer
from mjlab.sim.sim import Simulation


class F2LiveViewer:
  def __init__(self, sim: Simulation, dt: float, tracking_body: int) -> None:
    if not glfw.init():
      raise RuntimeError("Run the native viewer on an accessible graphical display.")
    try:
      if not glfw.get_primary_monitor():
        raise RuntimeError(
          "The X11 display has no active monitor. Use a nested display."
        )
    finally:
      glfw.terminate()
    self.sim = sim
    self.dt = dt
    self.paused = True
    self.next_step = 0.0
    self.keys: SimpleQueue[int] = SimpleQueue()
    self.data = mujoco.MjData(sim.mj_model)
    self.window = mujoco.viewer.launch_passive(
      sim.mj_model,
      self.data,
      key_callback=self.keys.put,
      show_left_ui=False,
      show_right_ui=False,
    )
    with self.window.lock():
      self.window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
      self.window.cam.trackbodyid = tracking_body
      self.window.cam.distance = 2.6
      self.window.cam.azimuth = 135
      self.window.cam.elevation = -12
    print(
      "[F2] Native viewer ready. Space: play/pause. Right: step. Esc: exit.", flush=True
    )

  def show(self, label: str, target: str = "", measured: str = "") -> None:
    if not self.window.is_running():
      return
    source = self.sim.data
    with self.window.lock():
      self.data.qpos[:] = source.qpos[0].cpu().numpy()
      self.data.qvel[:] = source.qvel[0].cpu().numpy()
      self.data.ctrl[:] = source.ctrl[0].cpu().numpy()
      self.data.time = source.time[0].item()
      mujoco.mj_forward(self.sim.mj_model, self.data)
    if self.window.is_running():
      self.window.set_texts(
        (
          None,
          None,
          "F2 live\nTarget (vx, vy, yaw)\nMeasured\nControls",
          f"{label}\n{target}\n{measured}\nSpace: play/pause   Right: step   Esc: exit",
        )
      )
      self.window.sync(state_only=True)

  def wait_for_step(self) -> bool:
    while self.window.is_running():
      try:
        key = self.keys.get_nowait()
      except Empty:
        key = None
      if key == glfw.KEY_ESCAPE:
        return False
      if key == glfw.KEY_SPACE:
        self.paused = not self.paused
      if self.paused and key == glfw.KEY_RIGHT:
        return True
      now = monotonic()
      if not self.paused and now >= self.next_step:
        self.next_step = now + self.dt
        return True
      sleep(0.005)
    return False

  def wait_until_closed(self) -> None:
    while self.window.is_running():
      try:
        if self.keys.get(timeout=0.05) == glfw.KEY_ESCAPE:
          return
      except Empty:
        continue

  def close(self) -> None:
    self.window.close()
