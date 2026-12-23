# Agent guide: bringing a new arm to the gift-box program

The workflow an agent follows with the gyre-ribbon MCP server (`gyre-ribbon mcp`, any MCP client), step by step; a person can
follow it with the commands in the table. The agent reports each step's result to the user before going on.

| MCP tool | command |
|---|---|
| `arm_boundary` | `gyre-ribbon boundary [ROBOT]` |
| `robot_import` | `gyre-ribbon calibrate ROBOT` (after writing the robot config) |
| `compat_check` | `gyre-ribbon check ROBOT` |
| `render_views` | (MCP only: the scene, wrist and overview cameras at the capture pose, as images) |
| `make_scenes` | `gyre-ribbon scenes` |
| `acceptance_prepare` | `gyre-ribbon prepare ROBOT SCENES OUT` |
| `batch_launch`, `batch_status` | `gyre-ribbon batch SCENES PREFIX` (`SWEEP=v2` for the lid sweep variant) |
| `acceptance_report` | `gyre-ribbon report PREFIX [REF_PREFIX]` |
| `deploy_init`, `deploy_steps`, `deploy_run_step` | `gyre-ribbon deploy init / steps / run` |

The program (giftbox/program/unbox.py) is validated in simulation on the reference arm, a UR5e + Robotiq 2F-85
(MuJoCo Menagerie models, `giftbox/robots/configs/ur5e.json`), with a calibrated scene camera and a wrist RGB-D camera. A new arm is brought in through the twin, never straight onto hardware.

## 1. Describe the robot

If the user's arm is one in the top-level `README.md` table "Reference arms" (UR5e, Piper, SO-101, Gen3, YAM, xArm7 + 2F-85, Panda),
start from its config in `giftbox/robots/configs/` and mount it as listed there, and give the user that row as the
reference result; the arms listed there as failing the checks need a different gripper or mount first.
`arm_boundary(robot)` returns a listed arm's validated box envelope in the twin (box height, length and rotation
ranges, and the full-episode results at the extremes); tell the user that envelope, and that it is a simulation
result, before going on. `arm_boundary()` lists the arms; an arm it does not list has not been validated.

Every arm is described by a robot config (JSON; `cell_info` lists the ones present). For a new arm write one next to
the user's URDF; `giftbox/robots/configs/examples/drake_panda.json` is a complete example and `giftbox/robots/urdf_import.py`'s
docstring defines every field. Read the URDF to fill it in:

- `model` (or `urdf`): the URDF or MJCF file. An MJCF's own actuators are replaced by the cell's servos.
- `arm_joints`: the joints from the base to the flange, in order (5 to 7).
- `gripper.type`: `parallel` (one or two prismatic finger joints, closed at 0; `open_m` = travel of one joint),
  `jaw` (one revolute jaw against a fixed one: `joint`, `closed`, `open` angles), `keep` (the model's own gripper
  actuator, e.g. a linkage: `actuator`, `closed_ctrl`, `open_ctrl`) or `attach` (a gripper model mounted on the
  flange: `model`, `attach_site` or `attach_to` + `xyz`/`rpy`, `actuator`, `pinch_body`).
- `fingers`: the two bodies that close on each other (fingertips; for a jaw: moving, fixed; a jaw's pinch sits
  `gripper.pinch_gap_mm`, default 4, off the fixed jaw so that jaw comes down beside the strip). The importer simulates
  the gripper closed and open and derives the pinch point (where the fingers meet, at the reference arm's height
  above the fingertips), the closing direction and which finger is "left". `pads.names` uses the model's own pad
  geoms (needed when the finger meshes overlap); otherwise pads are added on the inner faces.
- `approach`: `joint` (default: the last arm joint's axis) or `fingers` (the line from `hand_root` to where the
  fingers meet: for a hand whose fingers close off the wrist axis, e.g. YAM).
- `tcp` (optional): `site` or `link` + `xyz` to override the pinch position.
- `hand_root`: the first link of the hand (the flange link): contacts below it are what the wrist F/T reading sums.
- `wrist_camera`: from the user's hand-eye calibration (link, xyz, rpy of the optical frame: z forward, x right,
  y down; width, height, fx, fy, cx, cy). `"reference"` (or `{"reference": true, "shift": [x, y, z]}` in the pinch
  frame, m) puts it where the reference arm has it relative to the pinch (sim studies only).
- `mount`: `yaw_deg` so the arm faces the table (the cell's -y); `xyz` and `on_stand: false` for an arm on the table
  or a pedestal. `capture.xyz`: a lower capture pose for a short arm. `gyre-ribbon check ROBOT --search-mount` proposes
  both.
- `home_q`: a comfortable configuration (it biases the IK).
- `joint_calibration` (optional): the motor calibration (offset, sign per joint), kept for the real-robot bridge.

Ask the user for anything the URDF cannot tell (camera calibration, which finger is which, gripper travel). Do not
guess a hand-eye calibration.

Then `robot_import(config_path)`: it builds the robot, reports dropped geometry (missing mesh files) and the capture
configuration (the pose that gives the wrist camera the reference view of the box).
After any change to the robot config (mount, capture, camera, gripper), episodes remake their initial states
themselves: an initial state made for the old config is kept aside, not reused.

## 2. Compatibility check (seconds to minutes, no task simulation)

`compat_check(robot)`; `render_views(robot)` and look at the three images. The gates are anchored on the reference
cell. Typical failures and what to do:

- G1 capture: unreachable or within 0.05 rad of a joint limit -> `gyre-ribbon check ROBOT --search-mount` (it tries
  the stand, table positions closer to the box, pedestals and lower capture heights, and recommends one).
- G1b follow: the hand stays off its command (`max_err_mm`). A joint is held by a contact or at its effort limit.
  `self_contacts_at_capture` lists the robot's links touching each other: overlapping collision meshes of adjacent
  links in the model. Fix the model, or raise `effort` / `kp` if the servo is too weak.
- G2 reach < 98 % -> look at `worst`. Turns about the vertical failing on a wrist with limited roll: keep
  `fold_yaw: true` (default for imported robots; a symmetric parallel gripper closes along -u as well as u).
  An arm that cannot point straight down far out: first a mount that lets it (`--search-mount`: a pedestal, closer
  to the box); then `approach_tilt_deg` with `tilt_mode: "adaptive"` (straight down wherever the arm reaches it, else
  the least tilt). A tilt at every grasp fails G4b (radial: the outer finger sweeps the lid edge; about the closing
  axis: wide finger plates dig into the lid); the Piper passes from a 10 cm pedestal with the adaptive tilt and its
  tails grasped 6 mm higher (`policy.grasp_dz_mm`). Keep `fold_mode: "roll"` (default): of the two equivalent turns
  of a symmetric gripper the one that keeps the wrist roll away from its limits.
  Tail / pull points failing: the arm is too short or mounted too far; the cell's mount pose is part of the spec.
- G3 gripper: approach opening < 35 mm or the pads not meeting when closed (the ribbon is ~1 mm thick).
- G3b strip: the pads stay off a 1 mm strip closed at the pinch (`pad_to_strip_mm`); `other_hand_geoms_on_strip` names
  the finger geometry that holds it. A URDF's coarse finger collision (spheres, hulls) reaching past the pads into
  the jaw gap: set `finger_collision: "pads"`.
- G4 fingertip: the closed pads must cover the pinch height +-3 mm and the hand be <= 60 mm wide near the tips.
- G4b tail closing: grasps closed next to a stand-in of the box; a finger meeting the lid edge leaves the hand open
  or held up. Try `policy.grasp_dz_mm` (a few mm higher) before a mount change.
- G4c lid strokes: the lid probe and strokes on the bare stand-in lid; only the pads may touch the lid, at most
  0.5 mm deep, with no IK failure. The report names the cause (another hand part on the lid, pad depth, max tilt, IK
  failures): a hand part below the pads (added pads reach the fingertips with `pads.to_tip`, default), a tilted
  hand, a wrist at its limit (`fold_mode`), or the mount.
- G5 cameras: the largest box of the envelope in the wrist image at the capture pose and >= 90 % of its lid
  unoccluded from both cameras. An occluded wrist view: the hand-eye calibration (or the reference camera's `shift`)
  puts the camera behind the hand; move it. `self_in_tail_region` > 0: the arm or its mount (a pedestal) stands
  where the program looks for the raised tail; it needs the robot self-filter (`self_filter`, on by default for an
  imported arm: on the real robot the bridge must cut the URDF rendered at the joint readings from the depth images).
  `extra_lights` / `shadow_lights` not empty: the robot model brought its own light (Menagerie arms often have a
  gripper-tracking spotlight); `robot_import` drops model lights, so this means the model was built another way.
  On the real robot the same holds: a lamp on the arm or a hard shadow of the hand on the lid breaks colour-blind
  perception; light the cell diffusely.
- Opening the lid is not part of the task (gift boxes open in different ways): the program stops after cleaning the
  fingers, and compat_check's optional G7 (lid flip) is not a gate; do not report it.

Only tune what the config says (mount, home, tcp, pads); never edit the program to make a gate pass.

## 3. Acceptance in the twin (hours)

1. `make_scenes(out, n, envelope="wide")` (or reuse `scenes/dra_val10.jsonl`, the set the reference arm was run on),
   then `acceptance_prepare(robot, scenes)`.
2. `batch_launch(scenes=<prepared file>, prefix=<short id>)`; each episode takes one to several hours; poll `batch_status`.
3. `acceptance_report(prefix, ref_prefix)` with the reference batch on the same scenes (UR5e) when there is one.
4. Optional: the lid sweep v2 variant (`batch_launch(..., sweep="v2")`, docs/sweep_v2.md) when episodes fail on the
   lid (the sweep stopped with ribbon left). Compare it on the same scenes; report it as the variant, not the release.

Required per episode: knot released, ribbon cleared from the lid, no box/lid/table penetration and no ribbon
self-crossing, no ribbon left on the hand. Report the table and the verdict; for a failed episode read
`episode_log(run)` and say which step failed (tail grasp, pull, clearing strokes, finger cleaning, lid). Simulator
stalls are reported apart: they are simulation artefacts, not the arm's.

## 4. Deployment on the user's cell

Only after the arm passes in the twin. The user implements a `RobotAdapter` for their arm, gripper and cameras
(`examples/my_robot_adapter.py`; interface in `giftbox/deploy/adapter.py`). Then, with the user:

1. `deploy_init(robot, adapter="package.module:Class")` writes the deployment config and state. `adapter="sim"` runs
   the same steps on the twin behind the adapter interface: do that first to show the user what each step does.
2. `deploy_steps(config)` lists the steps in order, what each needs and must pass, and which have passed.
3. `deploy_run_step(step, config)` for each step in order; report the checks and hints. Before any step with
   `moves_arm: true`, say what the arm will do and get the user's go-ahead; the first motions run at reduced speed.
   Steps marked planned are not in this release: say so, and ask the user for the value from their own calibration
   (the adapter's optional `calibration()` method passes it in).
4. `first_run` only after `dry_run` passes, with the user watching and ready to stop the arm.

Never present twin results as real-robot results.
