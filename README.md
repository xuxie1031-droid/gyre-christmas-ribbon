# Gyre Christmas Ribbon: untie the bow and clear the ribbon with your own robot arm

<p align="center">
  <a href="docs/media/giftbox_grid8x8.mp4"><img src="docs/media/grid_poster.jpg" width="100%" alt="The program on eight robots in simulation"></a>
</p>

Ribbon manipulation on a gift box: a code-as-policy program unties the bow and clears the ribbon off the lid. It
finds the box and the bow in RGB-D, grasps the raised tail, pulls until it feels the knot let go and sweeps the
loose ribbon away. It is plain Python on perception and motion primitives, not a learned policy. This repository has
the program, the simulated cell it is validated in, the tools to bring in your own arm, and the interfaces to deploy
it.

<sub>Video: rendered from simulation, real time. Added for the video only: the cleared ribbon is helped to drop to the
table, and the bottom row (Unitree G1 + Sharpa Wave hand, not part of this release) uses a grasp assist and its own
hand-tilt rule. Three of that row's sweeps use lid sweep v2, which is included here as an opt-in variant.</sub>

## Install

Linux, Python 3.11, a GPU that renders with EGL.

```bash
git clone https://github.com/xuxie1031-droid/gyre-christmas-ribbon.git && cd gyre-christmas-ribbon
pip install -e .                                 # the command: gyre-ribbon; the Python package: giftbox
git clone https://github.com/google-deepmind/mujoco_menagerie ~/.cache/robot_descriptions/mujoco_menagerie
```

## Run it

```bash
gyre-ribbon check ur5e                       # static gates for the reference arm, about a minute
gyre-ribbon batch dra_val10.jsonl ref -j 4   # 10 randomized episodes, 1-3 h each on one core
gyre-ribbon report ref                       # once every episode has finished
```

Lid sweep v2, an opt-in variant of the lid-clearing step: `SWEEP=v2 gyre-ribbon batch ...`. It does not stop after a round
without progress, looks again before it calls the lid clear, and plans each stroke's hand rotation before the stroke.
In an A/B on six reference-arm scenes it left 1–8 % of the lid covered, where the release sweep left 9–20 %. Off by
default; see [docs/sweep_v2.md](docs/sweep_v2.md).

## Your arm, in simulation

1. Write `giftbox/robots/configs/<arm>.json`: model (URDF or MJCF), joints, gripper, fingers, mount. Start from the
   closest arm in the table below; `giftbox/robots/urdf_import.py` documents every field.
2. `gyre-ribbon calibrate <arm>` then `gyre-ribbon check <arm>`: every gate must pass.
3. `gyre-ribbon prepare <arm> dra_val10.jsonl mine.jsonl`, `gyre-ribbon batch mine.jsonl mine`, `gyre-ribbon report mine ref`:
   your arm and the reference on the same scenes, scored on knot untied, valid (no penetration), lid cleared, hand
   clean.

## With an agent

- **MCP**: register the stdio server `gyre-ribbon mcp` with your MCP client (`.mcp.json` in this repository has the
  entry), then ask, e.g., "here is my arm's URDF: can it untie the gift box?" The workflow the agent follows, tool by
  tool: [docs/agent_guide.md](docs/agent_guide.md).
- **Any other agent or script**: every step is a `gyre-ribbon` command; the deployment commands print JSON.

## On a real cell

Implement a `RobotAdapter` for your arm, gripper and cameras (`examples/my_robot_adapter.py`): joint trajectories, a
gripper opening, RGB-D frames, a wrist wrench. Inverse kinematics, camera models, the robot self-filter and the
program come from this package, with the same model and IK the twin validated. Touch comes from a touch provider
(`--touch`): this release has the contract and a reference computed from simulator contacts (not deployable), so a
real cell needs a deployable provider ([docs/deploy.md](docs/deploy.md), Touch).

```bash
gyre-ribbon deploy init --robot <arm> --adapter my_robot_adapter:MyRobotAdapter --touch <provider>
gyre-ribbon deploy steps --config deploy_<arm>/deploy_cfg.json      # 21 steps: identify, adapt, staged runs
gyre-ribbon deploy run camera_intrinsics --config deploy_<arm>/deploy_cfg.json
```

`--adapter sim` runs the same steps on the twin. Status: the interfaces and 15 of the 21 steps are implemented and run
end to end on the twin; no real robot has been validated yet. See [docs/deploy.md](docs/deploy.md).

## Reference arms

Simulation results. Box envelope: the range of box height, length and rotation over which the program untied the bow
(nominal box 16 x 10.5 x 9.6 cm). Full episodes: the release program at the envelope's extremes, passed / finished;
passed = untied, lid at most 10 % covered, no penetration.

| arm + gripper | config | mount | what the config adapts | checks | box envelope H / L / rotation | full episodes |
|---|---|---|---|---|---|---|
| UR5e + Robotiq 2F-85 (reference) | `ur5e` | robot stand | nothing | pass | 6.5–18 / 12–26 cm / ±50° | 6/6 |
| Kinova Gen3 + 2F-85 | `gen3` | robot stand | 2F-85 on the flange | pass | 6.5–18 / 12–26 cm / ±40° | 6/6 |
| xArm7 + 2F-85 | `xarm7_2f85` | robot stand | 2F-85 instead of the stock gripper (its model's pads stop 1–5 mm apart) | pass | 6.5–18 / 12–26 cm / ±40° | 6/6 |
| Franka Panda | `panda` | robot stand | fingertip collision shaped like the real tips (the URDF's spheres reach 4 mm past them); tail grasped 4 mm higher | pass | 6.5–18 / 12–26 cm / ±40° | 9/10 (2 sim stalls) |
| i2rt YAM | `yam` | 12 cm pedestal | fingertip bodies as fingers; tail grasped 6 mm higher | pass | 6.5–18 / 12–26 cm / ±30° | 5/6 |
| AgileX Piper | `piper` | 10 cm pedestal | adaptive approach tilt (≤ 25°); tail grasped 6 mm higher | pass | 6.5–15 / 12–20 cm / ±40° | 5/6 |
| SO-101 | `so101` | 18 cm pedestal | gripper torque limits; one-sided jaw: fixed jaw on the tail-tip side, 10 mm offset | all but G1b | 6.5–15 / 12–22 cm / −30…+45° | 1/4 (2 sim stalls) |

Every episode untied the bow. Lid left covered: Panda L 12 cm (16.5 %), YAM L 26 cm (13 %), Piper L 20 cm (10.3 %),
SO-101 H 15 cm (13 %), nominal (19.8 %) and +45° (28.8 %). On the four of these it was run on, the opt-in sweep v2 left
2–8 % ([docs/sweep_v2.md](docs/sweep_v2.md)). Sim stall: the contact solver stopped advancing, a simulation artefact;
listed, not counted.

`gyre-ribbon boundary <arm>` gives an arm's envelope and per-episode results; an arm not listed has not been validated.

## Layout

| path | what |
|---|---|
| `giftbox/program/` | the program (`unbox.py`, free parameters in `CapParams`); `sweep_v2.py`, the opt-in lid sweep |
| `giftbox/perception/` | box and ribbon from RGB-D, any colours |
| `giftbox/cell.py` | the interface between the program and a cell |
| `giftbox/sim/` | the simulated cell: scene, ribbon and knot, cameras, touch, checks |
| `giftbox/robots/` | robot configs and the URDF / MJCF importer |
| `giftbox/scenes/` | randomization and scene sets |
| `giftbox/evaluate/` | gates, paired acceptance, box envelopes |
| `giftbox/deploy/` | `RobotAdapter`, `AdapterCell`, deployment steps |
| `giftbox/mcp/` | MCP server (standard library only) |

Technical reference: [docs/reference.md](docs/reference.md).

## Third-party models

Robot and gripper models are not included; they load from your MuJoCo Menagerie checkout (`$MENAGERIE`), each under
its own license. The Panda's fingers come from Drake's Franka description (BSD-3-Clause), see
`giftbox/robots/configs/panda/`.

## License

Apache-2.0, see [LICENSE](LICENSE). Copyright 2026 Holocosm AI, Inc.
