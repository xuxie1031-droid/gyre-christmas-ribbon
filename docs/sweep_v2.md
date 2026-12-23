# Lid sweep v2 (opt-in)

An updated lid sweep, shipped as a variant beside the release program's: off by default, the release program
unchanged. Code: `giftbox/program/sweep_v2.py`.

```bash
SWEEP=v2 gyre-ribbon run dra_val10.jsonl dra_s0           # one episode
SWEEP=v2 gyre-ribbon batch dra_val10.jsonl ref_v2 -j 4    # a batch; compare with: gyre-ribbon report ref_v2 ref
```

Also: a scene's `"policy": {"sweep_v2": true}`, `CapParams(sweep_v2=True)`, or the MCP tool `batch_launch` with
`sweep: "v2"`.

## Why

The release sweep looks at the lid, plans one push per strand, makes the strokes and looks again. Where it falls short
(simulation, the 8x8 video runs and the reference-arm envelope runs):

| failure | what happens |
|---|---|
| early give-up | the sweep stops at the first round that does not lower the coverage by 2 points, often after 1-3 strokes |
| seen clear too early | the wrist camera estimates <= 10 % coverage while more of the lid is covered |
| hand frozen mid-stroke (G1 + Sharpa) | the arm re-chooses its hand rotation every 50 ms; the choice flips, the IK fails and the hand stops |

## What changes

Only the sweep step; finding the box, the untie, the lid probe and the finger cleaning are the release program's.

| switch (`CapParams`) | default with v2 | behaviour |
|---|---|---|
| no early give-up | always | a round without progress turns every strand to its next push direction; the sweep ends when the lid is clear, after 4 such rounds, or on the budget (`sweep_rounds_v2` 10, `sweep_total_v2` 30 strokes, `sweep_t_end` off) |
| `sweep_confirm` | on | a lid seen clear is looked at again from a second wrist pose (5 cm higher, 4 cm toward the robot); ribbon seen there keeps the sweep going (needs percept `any`) |
| `sweep_front` | on | strands may also go off the front edge, each off its nearest edge; off when the lid is flipped afterwards (`FLIP_LID=1`) |
| `stroke_restarts` | 2 | a stroke stopped by resistance before 85 % of its line starts again 1 cm behind where it stopped |
| `reach_check` | on | each stroke's hand rotation is planned before it starts (every 2 cm, the previous rotation if the IK can follow it, else the least turn that can) and held while it runs; lanes without a plan are skipped |

`reach_check` needs the cell's robot model (`rb`): the twin and `AdapterCell` have one, so the variant runs on the
deployment path unchanged.

## Results (simulation)

- **G1 + Sharpa** (video runs, the video's own G1 configuration): from the same initial states, v2 cleared the lid from
  11.2 % to 0 and from 13.2 % to 0 in 2 strokes each, where the release sweep left 8.4 % and 6.7 % with the hand frozen
  for 8 and 10.5 s. Two pairs only.
- **Reference arms**: an A/B from the same initial states (the release run's, replayed), on four envelope scenes where
  the release sweep left the lid covered and two where it cleared it. One episode per scene and sweep; all valid (no
  penetration), no lane skipped as unreachable.

| scene | lid left, release | lid left, v2 | v2 strokes (restarts) | release stopped | sweep end (sim s), release → v2 |
|---|---|---|---|---|---|
| Panda, L 12 cm | 16.5 % | 2.0 % | 6 (5) | no progress after 1 stroke | 28.7 → 68.7 |
| SO-101, nominal | 19.8 % | 3.7 % | 1 (1) | no progress after 1 stroke | 31.2 → 34.6 |
| YAM, L 26 cm | 13.0 % | 7.9 % | 2 (2) | no progress after 2 strokes | 31.9 → 36.1 |
| Piper, L 20 cm | 10.3 % | 2.2 % | 10 (7) | seen clear at 7.8 %, 10.2 % covered | 27.8 → 81.0 |
| Panda, nominal | 9.1 % | 0.7 % | 3 (0) | clear | 34.9 → 33.9 |
| UR5e, L 26 cm | 9.4 % | 1.9 % | 5 (1) | clear | 53.3 → 45.3 |

  v2 brought all six under the 10 % line; where the release sweep stopped early it costs up to 53 s more cell time
  (Piper). The Panda L12 release episode rerun from the package with v2 off reproduces the release log line for line.
  Simulation artefacts: the Piper and Panda L12 v2 runs logged brief contact-solver stalls (IPC CCD, at 32.8 s and
  24.3 s) and finished normally.

- **SO-101, randomized scenes** (`so101_dra10.jsonl`, the same initial states for both): in two scenes (s1, s6) the
  contact solver stalled before the sweep in both runs (a simulation artefact; listed, not counted). Of the other
  eight, passed (untied, lid <= 10 % covered, valid): release 5/8, v2 8/8.

| scene | lid left, release | lid left, v2 | note |
|---|---|---|---|
| s0 | 0.5 % | 0.8 % | |
| s3 | 11.7 % | 0.7 % | release: 2.7 % at its last look, ribbon back on the lid by the end |
| s4 | 1.1 % | 0.2 % | |
| s5 | 19.8 % | 3.7 % | release: no progress after 1 stroke |
| s7 | 5.1 % | 8.2 % | |
| s8 | 4.5 % | 4.7 % | |
| s11 | 0.0 % | 0.8 % | |
| s12 | 31.5 %, knot kept | 4.2 % | three grasps did not release the knot in either run; in v2 a lid stroke loosened it (58.7 s) |

## Limits

- Simulation only; no real robot has run either sweep.
- More strokes cost more cell time: the budget is 30 strokes against the release sweep's 12.
- The confirming look only runs with percept `any` (the default for randomized scenes).
