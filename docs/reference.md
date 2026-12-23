# Technical reference (the giftbox package)

The code in giftbox/. For installation and the steps to bring in an arm, see the top-level README.

## What is simulated

* **Scene** (`sim/scene.py`, `sim/knot.py`):
  * a box with a paperboard lid that overhangs the far wall by a lip;
  * an organza ribbon (2-D flex, self-collision on) wrapped round the box and tied in a four-layer bow.
  * The knot is a set of equality constraints. They are released when the pulled tail's tension exceeds `F_rel`, and
    the ribbon continues on an "untied" twin model (`sim/phase_switch.py`).
* **Environment** (`sim/env.py`, `sim/camera.py`, `sim/robot.py`): what a real cell gives a program, and nothing
  else:
  * RGB-D from a fixed scene camera and from a wrist camera, both with calibrated poses;
  * per-pad touch, computed here from simulator contacts;
  * a wrist force reading;
  * robot kinematics and motion primitives.

  The penetration checks, the self-crossing checks and the truth metrics belong to the simulator. The program never
  reads them.
* **Program** (`program/unbox.py`, free parameters in `CapParams`), in order:
  1. find the box and the bow;
  2. grasp the raised tail;
  3. pull it out and up, reading the knot release from touch;
  4. lay the tail down beside the box and check the fingers by touch;
  5. probe the lid height once;
  6. push the ribbon off the lid strand by strand. A stroke ends at 1 N of resistance; sweeping ends when a round no
     longer lowers the estimated coverage, or after 12 strokes. The opt-in sweep v2 (`program/sweep_v2.py`,
     `SWEEP=v2`) changes this step only: see [sweep_v2.md](sweep_v2.md).

## Modules

| module | role |
|---|---|
| `cell.py` | the cell interface: what the program calls (`Cell`), implemented by `sim.env.GiftEnv` and `deploy.cell.AdapterCell` |
| `program/unbox.py`, `program/frames.py` | the program and `CapParams`; the environment seen in the robot base frame or the box frame |
| `program/sweep_v2.py` | the opt-in lid sweep variant (`CapParams.sweep_v2`, `SWEEP=v2`) |
| `perception/any_colour.py`, `perception/colour.py` | colour-agnostic perception (box from depth, ribbon = what is neither box, table nor hand); the tuned colour masks of the nominal scene |
| `sim/scene.py`, `sim/knot.py`, `sim/ribbon_geom.py`, `sim/phase_switch.py` | scene parameters `FP`, model XML, ribbon and bow layout, the untied twin model |
| `sim/env.py`, `sim/robot.py`, `sim/camera.py` | the simulated cell (`GiftEnv`), the robot controller (IK, gripper, pads), RGB-D cameras with calibration error |
| `sim/penetration.py`, `sim/replay.py` | penetration / self-crossing checks; replay recording for offline rendering |
| `robots/spec.py`, `robots/urdf_import.py`, `robots/configs/` | `RobotSpec`, the reference capture pose and wrist camera (`REF`), DLS IK; an arm from its URDF or MJCF plus a JSON config |
| `scenes/randomize.py`, `scenes/make.py`, `scenes/init_state.py`, `scenes/setup.py`, `scenes/data/` | randomization ranges, scene files, settled initial states, scene sets |
| `run.py`, `batch.py` | one episode; every scene of a file, one process each |
| `evaluate/compat.py`, `evaluate/acceptance.py`, `evaluate/summary.py`, `evaluate/boundary.py` | static gates; paired acceptance; per-run table; validated box envelopes |
| `deploy/adapter.py`, `deploy/cell.py`, `deploy/sim_adapter.py`, `deploy/steps.py`, `deploy/cli.py` | the driver interface, the cell on top of it, the twin behind it, the deployment steps and their command line |
| `mcp/server.py` | MCP server (stdio, standard library only) |
| `scenes/data/` | `dra_val10.jsonl` (10 randomized scenes), `nominal10.jsonl` (no randomization), `<arm>_dra10.jsonl` (`dra_val10` prepared per arm), `dr10_*.jsonl` (more randomized scenes) |

## Robot config

The `robots/urdf_import.py` docstring documents every field, and the configs in `robots/configs/` are worked examples. These
keys adapt an arm without touching the program:

| key | use |
|---|---|
| `fingers` | the two bodies whose tips close on each other: the fingertip bodies, not the finger roots (YAM: `lf_down`, `rf_down`; with the roots its fingertips collided when closing) |
| `pads.names` | the model's own pad geoms, if it has them (2F-85 `left_pad1`...); otherwise pads are added on the fingertips |
| `mount` | where the arm stands: `xyz`, `yaw_deg`, `on_stand` (false removes the stand, e.g. for a small arm on a pedestal beside the box) |
| `finger_collision` | `"pads"`: replace the fingers' own collision geometry with the pads and a box behind each, for a model whose coarse finger collision reaches past the pads into the jaw gap (G3b fails; Drake's Panda URDF) |
| `home_q` | the arm's home; it biases the IK toward one branch for the capture configuration |
| `approach_tilt_deg`, `tilt_mode` | for an arm that cannot point straight down everywhere; `"adaptive"`: straight down where reachable, else the least tilt |
| `policy` | program parameter deltas for this arm, e.g. `grasp_dz_mm` (grasp the tail higher when the fingertips reach far below the pinch and land on the lid: Piper 6, YAM 6, Panda 4), `place_dx` / `place_dy` (where the tail is laid down) |
| `gripper.force`, `gripper.squeeze_N` | clamp and squeeze of a jaw / parallel gripper; set them to the real gripper's limits (SO-101: 1.47 / 0.735 N m) |
| `gripper.pinch_gap_mm`, `pads.to_tip` | a jaw's pinch offset from the fixed jaw; added pads stretched down to the fingertips |
| `fold_yaw`, `fold_mode` | a symmetric gripper on a wrist with limited roll takes the equivalent turn that keeps the roll away from its limits |
| `self_filter`, `settle_before_grasp` | cut the arm and its mount from the depth images; let the arm arrive before the gripper closes (both on by default) |

A model's own lights are dropped on import, because the cell's lighting is the scene's.

## Checks

`gyre-ribbon check` gates, with nothing moving yet. The thresholds are anchored on the reference arm.

| gate | passes when |
|---|---|
| G1 capture | the capture pose (same camera view as the reference) is reachable with a joint-limit margin |
| G1b follow | driven by its servos from the capture pose, the arm makes the first moves of a tail grasp; after each, the pinch is within 1 mm of the command |
| G2 reach | the program's waypoints are reachable along the IK path for the box placements drawn |
| G3 gripper | the gripper opens wide enough and the pads meet when closed |
| G3b strip | closing on a 29 x 1 mm strip at the pinch, both pads touch it (no other part of the fingers holds it first) |
| G4 fingertip | the closed pads cover the pinch height, and the hand is <= 60 mm wide near the tips |
| G4b closing | tail grasps made as the program makes them, next to a stand-in box, close (pads <= 2 mm apart) on >= 90 % |
| G4c strokes | the lid probe finds the lid; on every stroke only the pads touch it (<= 0.5 mm), with no IK failure |
| G5 cameras | the box is inside the wrist image and >= 90 % of the lid is visible from both cameras; no extra lights |
| G6 sensing | both fingers have pads and the hand has bodies for the wrist force reading |

The `gyre-ribbon report` gates, per episode:

- **untie:** the knot is released.
- **valid:** no penetration of the box, lid or table; no ribbon self-crossing; the ribbon goes at most 1 mm into a
  pad (outside the accepted artefacts below).
- **lid_clear:** at most 15 % of the lid is still covered.
- **hand_clean:** no ribbon is left on the hand.

An arm passes when each gate holds on >= 90 % of the episodes and it is not worse than the reference by more than
one episode on the same scenes.

Simulator artefacts. These are labelled in the reports, not fixed:

- **Pad contact.** Ribbon-box, ribbon-lid, ribbon-table and ribbon-ribbon contact use IPC. Ribbon-pad contact is a
  MuJoCo soft constraint, so the ribbon can sink into a pad.
  * Accepted: during the release window (<= 1.5 s after the hand opens); in a grasp squeeze up to 1 mm; on a stroke
    that starts with ribbon already in a pad; and during an IPC stall.
  * Anything deeper or elsewhere makes the episode invalid. On the 2F-85 this happens when the pads close to a 0 mm
    gap on the ribbon, or when ribbon stays caught in a pad after the release window.
  * Touch and force readings in these intervals are not realistic.
* **IPC stalls.** These are steps without a feasible advance (`IPC: CCD stalled` in the log).
  * After 3 stalled steps in a row the pads switch to compliant contact.
  * A watchdog ends an episode that makes less than 0.5 s of simulated progress in 1800 CPU s. The report shows it
    as `SIM_STALL`, counted at its last state.
  * Ribbon wedged in a closing jaw makes stalls frequent (SO-101); they also make episodes slow.

## Running details

- **New scenes:**
  ```bash
  gyre-ribbon scenes my.jsonl 20 --groups scene,physics,obs,policy --scale 1.0 --seed 1
  ```
- **Video:** `gyre-ribbon batch SCENES PREFIX --video` records the `gb_close` camera; `VIDEO_CAMS` picks others.
- **Per-phase cost:** `gyre-ribbon run` prints a `TIME sim_t wall_s cpu_s step` line after every program step.
- **Summary:** `gyre-ribbon summary PREFIX_` prints one row per run; `gyre-ribbon report PREFIX` gives the gates.
- **Logs:** they go to `GIFTBOX_OUT` (default `./out`). Initial states are cached in `GIFTBOX_INIT_DIR` (default
  the same directory).

## Domain randomization

The source of truth is `giftbox/scenes/randomize.py`.

- A scene line stores the sampled values of every group, so an episode can be reproduced from its line.
- Groups left out stay nominal.
- `--scale` shrinks all ranges toward nominal.

| group | what | ranges (nominal) |
|---|---|---|
| scene (visible, wide) | box L / W / H | 135-165 / 100-120 / 80-100 mm (150 / 110 / 90) |
| | box position | +-15 mm in x and y |
| | lid lip overhang | 6-10 mm (8) |
| | ribbon width | 21-29 mm (25) |
| | bow: tail length, tail angle, loop size | 85-115 mm, 28-42 deg, 28-36 mm |
| | bow position on the lid | +-6 mm along the band, +-10 mm across |
| scene (invisible, narrow) | ribbon friction, linear density, Young's modulus, bending yield, damping | 0.25-0.45, 1.0-1.4 g/m, 1.5-2.7 GPa, 0.8-1.3e-3, 0.7-1.4e-3 |
| | box friction, lid paperboard stiffness | 0.28-0.45, 1.2-2.1 GPa |
| physics | knot release tension above rest | 65-95 mN (80) |
| | untied ribbon: curl kept, stiffness | 20-40 %, 0.5-0.9 GPa |
| | gripper pad friction | x0.8-1.25 |
| obs | fixed camera extrinsics error | +-2 mm, +-0.3 deg per axis |
| | wrist camera hand-eye error | +-1.5 mm, +-0.4 deg per axis |
| | intrinsics error | focal +-0.8 %, principal point +-2 px |
| | depth (D435-like) | sigma = k z^2, k 1-4 /m; random dropout <= 2 %; dropout at depth edges <= 50 % |
| | RGB | noise sigma <= 3/255, exposure x0.92-1.08, contrast x0.92-1.08, residual white balance x0.985-1.015 per channel |
| | lighting | intensity x0.75-1.25, direction +-12 deg per light |
| | colours | ribbon hue 322-344 deg, sat 0.30-0.44, alpha 0.45-0.65 (pink organza); box hue 254-268 deg (purple board) |
| | touch | gain x0.85-1.15 per pad, noise <= 15 mN, centroid noise <= 0.3 mm, contact threshold 1-8 mN |
| | wrist force sensor | noise <= 50 mN |
| | TCP calibration offset | +-1 mm in x, y; +-0.5 mm in z |
| policy (`CapParams`) | grasp offset, close ramp, approach height | +-1.5 mm up, +-2 mm across; 0.8-1.3 s; 50-90 mm |
| | pull: out / up / yaw / duration; release threshold | 40-60 mm, 50-70 mm, +-12 deg, 1.6-2.4 s; 20-30 % of peak |
| | tail placement | +-20 mm |
| | strokes: pitch, overshoot past the edge, touchdown behind the strand, speed, transfer height, order | 26-32 mm, 4-9 mm, 12-18 mm, 0.08-0.12 s per 8 mm, 15-25 mm, either |

Not randomized here: box yaw (the arm envelopes vary it separately, up to +-50 deg; the program finds the box's yaw
and works in its frame), the table and robot, the ribbon mesh resolution,
the stroke force limit (1 N) and the sweep budget (12 strokes). Touch is computed from simulator contacts.
