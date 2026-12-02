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
    self.forward_speed = 0.0
    self.speed_limit: float | None = None
    self.speed_entry: str | None = None
    self.label = ""
    self.measured = ""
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
    self.label, self.measured = label, measured
    self.show_status(target)
    self.window.sync(state_only=True)

  def show_status(self, target: str = "") -> None:
    controls = "Space: play/pause   Right: step   Esc: exit"
    if self.speed_limit is not None:
      target = f"{self.forward_speed:+.3f}, +0.000, +0.000"
      controls += "\nW/S: speed +/-0.05   0: stop   V: enter exact speed"
      if self.speed_entry is not None:
        controls += f"\nEnter target (m/s): {self.speed_entry}"
    if self.window.is_running():
      self.window.set_texts(
        (
          None,
          None,
          "F2 live\nTarget (vx, vy, yaw)\nMeasured\nControls",
          f"{self.label}\n{target}\n{self.measured}\n{controls}",
        )
      )

  def adjust_speed(self, key: int) -> None:
    assert self.speed_limit is not None
    speed = self.forward_speed
    if key == glfw.KEY_V:
      self.speed_entry = "" if self.speed_entry is None else None
    elif self.speed_entry is not None:
      if key == glfw.KEY_ENTER or key == glfw.KEY_KP_ENTER:
        if self.speed_entry.strip("."):
          speed = float(self.speed_entry)
        self.speed_entry = None
      elif key == glfw.KEY_BACKSPACE:
        self.speed_entry = self.speed_entry[:-1]
      elif len(self.speed_entry) < 12:
        if glfw.KEY_0 <= key <= glfw.KEY_9:
          self.speed_entry += str(key - glfw.KEY_0)
        elif glfw.KEY_KP_0 <= key <= glfw.KEY_KP_9:
          self.speed_entry += str(key - glfw.KEY_KP_0)
        elif (
          key in (glfw.KEY_PERIOD, glfw.KEY_KP_DECIMAL) and "." not in self.speed_entry
        ):
          self.speed_entry += "."
    elif key == glfw.KEY_W:
      speed = round(speed + 0.05, 6)
    elif key == glfw.KEY_S:
      speed = round(speed - 0.05, 6)
    elif key in (glfw.KEY_0, glfw.KEY_KP_0):
      speed = 0.0
    else:
      return
    self.forward_speed = min(self.speed_limit, max(0.0, speed))
    self.show_status()

  def wait_for_step(self) -> bool:
    while self.window.is_running():
      try:
        key = self.keys.get_nowait()
      except Empty:
        key = None
      if key == glfw.KEY_ESCAPE:
        return False
      if self.speed_limit is not None and key is not None:
        self.adjust_speed(key)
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
