# Deploying the program on a real cell

The adaptation flow is the process a real deployment goes through: identify the robot as built, measure the cell and
the task, check the measured numbers in the twin, then run in stages. This release has not been validated on a real
robot. Every implemented step runs end to end on the twin through `SimAdapter`, the simulator behind the same
interface your robot implements.

## Layers

```
program (giftbox/program/unbox.py)
   |  Cell interface (giftbox/cell.py): move / hold / grasp / release, views, touch, wrist force
   v
AdapterCell (giftbox/deploy/cell.py)       <- this package: IK and joint trajectories, camera models,
   |                                          robot self-filter, touch provider
   |  RobotAdapter (giftbox/deploy/adapter.py)
   v
your driver (examples/my_robot_adapter.py) <- you: joint trajectories, gripper, RGB-D frames, wrist wrench
```

In the twin, `GiftEnv` implements the Cell interface directly; `GIFTBOX_VIA_ADAPTER=1 gyre-ribbon run ...` runs the
program through `AdapterCell` over `SimAdapter` instead, which is the real-cell code path.

## What the program needs from the arm

Motions are planned in joint space with the robot config's model and the twin's IK, in 50 ms segments, so the arm
never switches IK branch next to the box (vendor Cartesian moves can). The program makes its guarded motions (stop on
touch or force) from short moves and the readings in between, so the cell's latency sets how far a motion overshoots:

| motion | stops on | threshold | budget (sense -> stop) |
|---|---|---|---|
| lid probe | touch on the pads | 0.3 N | <= 50 ms at 20 mm/s (1 mm overtravel) |
| tail grasp | both pads in contact | 0.2 N each | gripper force-limited; closing <= 1.2 s |
| pull | tension collapse | release by touch | 50 ms |
| sweep stroke (pads 0.65 mm over the lid) | resistance | 1 N | 50 ms at the stroke speed |

## RobotAdapter

```python
class RobotAdapter(Protocol):
    def joint_positions(self) -> tuple[np.ndarray, float]   # rad, timestamp
    def time(self) -> float
    def status(self) -> RobotStatus                          # ready / protective stop / e-stop / fault
    def move_joints(self, traj: JointTrajectory) -> MoveResult
    def wait(self, seconds: float) -> None
    def stop(self) -> None
    def gripper(self, opening: float, force_n: float | None = None) -> None   # 0 closed .. 1 open
    def gripper_state(self) -> GripperState
    def wrist_wrench(self) -> tuple[np.ndarray, float] | None
    def cameras(self) -> dict[str, CameraStream]             # {"fixed": ..., "wrist": ...}
    # optional: calibration() -> Calibration
```

## Steps

`gyre-ribbon deploy steps` lists them with their inputs, outputs and acceptance checks; `gyre-ribbon deploy run STEP` runs one
and stores its report in `deploy_state.json`. A step that moves the arm runs at its stage's speed and needs the
operator's go-ahead. The same commands are MCP tools (`deploy_init`, `deploy_steps`, `deploy_run_step`).

| group | step | status | acceptance |
|---|---|---|---|
| A robot | robot_model_check | planned | FK residual < 1 mm / 0.3°; no joint sign error |
| | camera_intrinsics | from the driver | consistent with the image (board RMS < 0.5 px: planned) |
| | head_extrinsics | provided calibration | (board residual < 2 mm: planned) |
| | wrist_handeye | provided calibration | (< 1.5 mm, < 0.4° over 12 views: planned) |
| | pinch_tcp | planned | < 1 mm |
| | gripper_profile | implemented | width falls monotonically with the command |
| | servo_profile | implemented | end error < 3 mm at 20 mm/s, settle < 0.5 s |
| | sensing_profile | implemented | touch 3σ < 0.067 N, wrist force 3σ < 0.33 N |
| B cell | table_and_region | implemented | plane RMS < 2 mm, tilt < 1° |
| | robot_self_filter | applied by AdapterCell; check planned | < 1 % arm pixels left |
| | capture_pose | implemented | reached < 1 mm, joint margin ≥ 0.1 rad, box in the wrist view |
| | box_geometry | implemented | scene vs wrist camera within 2 mm / 1° |
| | envelope_check | implemented | inside the arm's validated envelope |
| | ribbon_model | implemented | ribbon vs box colour dE ≥ 25 |
| | ribbon_state | implemented | raised-tail target stable over 3 looks (< 3 mm) |
| | touch_runtime | implemented | touch API 1; canvas complete and typed; read p95 < 25 ms; a deployable provider |
| C twin | twin_acceptance | planned (use `gyre-ribbon prepare / batch / report` on the measured box) | the arm table's criteria |
| D staged | dry_run | implemented | the program's poses 5 cm above their targets: no IK branch change, no fault |
| | contact_dry_run | planned | probe within 2 mm of vision; strokes < 1 N |
| | shadow_run | planned | operator review of each phase |
| | first_run | implemented | the program's own gates |

Speeds by stage: dry run 25 %, first run 50 %. Planned steps are not in this release: measure the value by hand or
pass it in through the adapter's `calibration()`.

## Touch

The program reads a touch canvas per pad between motion segments; where it comes from is a touch provider
(`giftbox/deploy/touch.py`, touch API 1). This release has the contract and a reference provider computed from the
simulator's contacts (`sim`, not deployable); a real cell needs a deployable provider.

**Canvas** (`PAD_FIELDS`), per pad `left` / `right`:

| field | type | unit | meaning |
|---|---|---|---|
| `contact` | bool | | the pad touches something other than the robot |
| `area` | float | mm² | contact area in the pad plane |
| `centroid` | 2-vector | mm | contact centroid in the pad plane |
| `depth` | float | mm | deepest indentation |
| `force` | float | N | normal force |
| `shear` | 2-vector | N | tangential force in the pad plane |
| `onset`, `slip` | bool | | contact began / the centroid moved > 1 mm since the last reading |
| `masked` | bool | | reading not reliable (e.g. while the gripper opens); the program skips it |
| `n` | int | | contact points (0: no contact) |
| `F_world` | 3-vector | N | force on the pad, robot base frame |

**Provider** (`TouchProvider`): `deployable`, `api_version`; `bind(ctx)` once when the cell is built; `read(t)` at
every reading, within 25 ms (half a control segment); `status()` (model, licence, health); `close()`.

**Context** (`TouchContext`, built by `AdapterCell`): what a provider may read, when it needs it: the robot config,
the measured joints and gripper, the wrist wrench, the pads' poses (from the robot model at the measured joints) and
sizes, the wrist camera's view, the calibration.

**Choosing one**: `gyre-ribbon deploy init ... --touch NAME`, where NAME is `sim`, an installed provider package (it
registers its class under the entry-point group `gyre_ribbon.touch`) or `package.module:Class`
(`examples/my_touch_provider.py` is a template). In the twin, `GIFTBOX_VIA_ADAPTER=1 TOUCH=NAME gyre-ribbon run ...`
runs whole episodes on a provider's canvas, so the program's thresholds (probe 0.3 N, hold 0.2 N, stroke 1 N) can
be checked on the signal a real cell will get.

## Safety

Keep an e-stop in reach for every step that moves the arm. Run the twin (`--adapter sim`) first to see what each
step does. The program does not check workspace limits or keep-out zones itself: configure them in your controller.
