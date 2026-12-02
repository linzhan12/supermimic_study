"""Run an archived F2 configuration in the native MuJoCo viewer."""

import argparse
import json
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

from eval_f2 import Config, evaluate, sha256


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("result_dir", type=Path)
  parser.add_argument("--case", default="stand_start")
  parser.add_argument("--contact-adapter", type=Path)
  parser.add_argument(
    "--interactive",
    action="store_true",
    help="Control forward speed in the viewer instead of using the case commands.",
  )
  args = parser.parse_args()
  summary = json.loads((args.result_dir / "summary.json").read_text())
  case = summary["cases"].get(args.case)
  if case is None or "planned" not in case["routes"]:
    parser.error(f"No planned scenario {args.case!r} in {args.result_dir}.")

  planning = summary["planning"]
  adapter_hash = planning.get("contact_adapter_sha256")
  if adapter_hash and args.contact_adapter is None:
    parser.error("This result requires --contact-adapter with its original checkpoint.")
  if args.contact_adapter is not None and sha256(args.contact_adapter) != adapter_hash:
    parser.error("The contact adapter differs from the archived checkpoint.")

  config_keys = {field.name for field in fields(Config)}
  options = {k: v for k, v in planning.items() if k in config_keys}
  for key in ("steering_ingress_phases", "adapter_probe_phases"):
    if key in options:
      options[key] = tuple(options[key])
  options["reference_bank"] = Path(planning["bank"])
  for key in ("low_pace_bank", "fixed_plan_dir"):
    if options.get(key) is not None:
      options[key] = Path(options[key])

  if args.case.startswith("steady_forward_"):
    speed = args.case.removeprefix("steady_forward_").replace("p", ".")
    options["extra_forward_speeds"] = (float(speed),)
  options["steady_forward"] = args.case == "steady_forward"
  options["multispeed_profile"] = args.case == "multispeed_profile"
  options["walk_frame" if args.case == "walk_start" else "stand_frame"] = case[
    "reference_frame"
  ]

  with TemporaryDirectory(prefix="supermimic-f2-viewer-") as scratch:
    evaluate(
      Config(
        checkpoint_dir=Path(summary["actor_checkpoint"]).parent,
        motion_file=Path(summary["motion_file"]),
        output_dir=Path(scratch) / "run",
        task_id=summary["task_id"],
        seed=summary["seed"],
        device=summary["device"],
        cases=(args.case,),
        planned_only=True,
        native_viewer=True,
        manual_speed=args.interactive,
        record_posture=args.case.startswith("steady_forward") and not args.interactive,
        contact_adapter=args.contact_adapter,
        **options,
      )
    )


if __name__ == "__main__":
  try:
    main()
  except KeyboardInterrupt:
    pass
