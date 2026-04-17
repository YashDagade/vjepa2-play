# V-JEPA2-AC Repo Changes

## Goal

This repo was updated to reproduce the V-JEPA2-AC post-training setup on a single H100 using a preselected ~60 GB DROID raw subset, while keeping the pretrained V-JEPA2 backbone fixed as the initialization source.

The immediate objective is:

- Start from `/workspace/vjepa2/checkpoints/vitg.pt`.
- Train the AC predictor on the DROID subset only.
- Run a 9-hour single-GPU experiment on Runpod.
- Log training and qualitative planning progress to Weights & Biases.
- Save planning-centric preview media instead of raw dataset clips.

## What Changed

### 1. Fresh-machine bootstrap

The Runpod environment was bootstrapped for this repo and the dependency surface was tightened so the training and test flows work on a fresh machine.

Key changes:

- `requirements.txt`
  - Added missing runtime dependencies used by the DROID tooling and trainer.
  - Added `pytest` because the existing test suite imports it on fresh machines.
- Installed `pip install -r requirements.txt`.
- Installed `pip install -e .`.

### 2. DROID subset materialization flow

The repo now has a proper subset download/materialization path driven directly by the selected-episode metadata.

Relevant files:

- `app/vjepa_droid/tools/download_droid_raw_subset.py`
- `app/vjepa_droid/runpod.py`
- `app/vjepa_droid/tools/README.md`
- `README.md`

Behavior:

- Reads `selected_episodes.json`.
- Downloads each selected object from `https://storage.googleapis.com/gresearch/<object_name>`.
- Resumes safely by skipping files whose size already matches.
- Verifies completeness against the selection metadata.
- Regenerates train/qual manifests after the subset is materialized.
- Writes an integrity report to:
  - `/workspace/datasets/droid_raw_subset_60gb/download_integrity_summary.json`

Subset status:

- Selected episodes: `3165`
- Selected files: `15864`
- Materialized size: about `58.807 GB`
- Manifest counts:
  - Train: `3157`
  - Qual: `8`

### 3. Single-H100 run config

The run is now configured explicitly for a local single-H100 Runpod job.

Relevant config:

- `configs/train/vitg16/droid-raw-subset-60gb-runpod.yaml`

Important settings:

- Device: `cuda:0`
- Batch size: `6`
- Workers: `6`
- Prefetch factor: `4`
- Video reader threads: `4`
- Frames per clip: `8`
- FPS: `4`
- Crop size: `256`
- Predictor depth: `24`
- Predictor embed dim: `1024`
- Predictor heads: `16`
- `use_rope: true`
- `use_sdpa: true`
- `use_activation_checkpointing: true`
- `load_predictor: false`
- `context_encoder_key: target_encoder`
- `target_encoder_key: target_encoder`
- Wall-clock runtime limit: `9` hours
- Wall-clock checkpoint cadence: every `30` minutes
- Timestamped checkpoint retention: `3`

### 4. MPC diagnostics and planning metrics

The qualitative path now records planning information instead of just saving dataset frames.

Relevant files:

- `app/vjepa_droid/mpc.py`
- `app/vjepa_droid/train.py`
- `tests/models/test_droid_mpc.py`

What changed:

- `cem(...)` can now return diagnostics in addition to the final action sequence.
- Logged diagnostics include:
  - elite mean cost per CEM iteration
  - elite min cost per CEM iteration
- Qualitative evaluation now logs:
  - `planning_goal_l1`
  - `expert_plan_l1`
  - `cem_elite_mean_cost`
  - `cem_elite_min_cost`
  - planned pose rollout
  - planned latent rollout distance-to-goal

### 5. Planning-first qualitative artifacts

The old preview behavior was not good enough for this project. The point of this run is to inspect planning quality, not to watch a plain DROID clip or a fake browser video of offline data.

The qualitative renderer in `app/vjepa_droid/train.py` was rewritten so the saved artifacts are static planning images instead of GIF/MP4 media.

The current qualitative artifact set focuses on the two things that matter most:

- projected latent trajectory of the observed demo vs planned rollout
- end-effector XY path for demo vs plan

Outputs now written per qualitative snapshot:

- `epoch*_itr*_planned_latent_trajectory.png`
- `epoch*_itr*_end_effector_path.png`
- `epoch*_itr*_summary.json`
- `epoch*_itr*_sample*.npz`

The renderer was also resized so each plot fills its own frame cleanly. The chopped bottom-right panel issue from the old dashboard is gone because the end-effector path is now exported as its own full-size image.

Relevant output directory:

- `/workspace/vjepa2/runs/droid/raw_subset_60gb_vitg16_256px_8f/qualitative`

### 6. WandB logging and resume safety

Two operational problems were fixed:

- Media/logging fit
  - WandB now logs static planning images instead of browser-sensitive videos.
  - The logged image keys are the planning plots themselves, not a stitched offline “rollout video.”
- Resume-time step regression
  - The trainer now guards WandB logging against step regressions after resume.
  - This prevents metrics/media from being silently dropped when the local checkpoint step is behind the already-synced WandB step.

Relevant file:

- `app/vjepa_droid/train.py`

### 7. Qual manifest validation

One subtle issue showed up during qualitative snapshots: an 8-entry qual manifest can still fail to produce 8 valid trajectories if one of those selected clips is too short for the `8-frame @ 4 fps` requirement.

This was fixed by validating candidate qual trajectories during manifest generation.

Relevant files:

- `app/vjepa_droid/runpod.py`
- `app/vjepa_droid/tools/download_droid_raw_subset.py`
- `tests/datasets/test_droid_runpod_utils.py`
- `tests/datasets/test_download_droid_raw_subset.py`

Current state:

- The qual manifest at `/workspace/datasets/droid_raw_subset_60gb/manifests/droid_qual_paths.csv` was regenerated.
- It now contains `8` trajectories that all satisfy the minimum clip-length requirement for the current qualitative sampling configuration.

## How MPC Works Here

The qualitative planner uses latent-space CEM over the action-conditioned world model.

High-level flow:

- Encode the clip with the target encoder.
- Use the first frame latent as planning context.
- Use the last frame latent as the goal.
- Use the current robot pose as the initial pose condition.
- Optimize a short action sequence with CEM.

Important implementation details:

- Planner entrypoint: `app/vjepa_droid/mpc.py::cem`
- Objective:
  - L1 distance between the predicted final latent frame and the goal latent frame.
- Search space:
  - CEM samples a condensed 4D action sequence.
  - The 4 optimized dimensions are translation `(dx, dy, dz)` plus gripper.
  - Rotation dimensions are currently held at zero in the expanded 7D action vector.
- Rollout:
  - For each CEM candidate, the world model rolls the latent state and pose forward.
  - The final predicted latent is compared to the goal latent.
- Selection/update:
  - Keep the top-k lowest-cost candidates.
  - Update mean/std with momentum.
  - Record elite mean/min cost traces for diagnostics.

Current qualitative MPC settings:

- rollout: `2`
- samples: `200`
- topk: `10`
- cem_steps: `8`
- momentum_mean: `0.15`
- momentum_std: `0.15`
- maxnorm: `0.05`

## If We Replace DROID With Our Own Data or Simulation Data

This repo is no longer tied to DROID conceptually, but the current implementation does make very specific assumptions about file layout and state/action semantics. If we swap the dataset, the amount of code we need to change depends on whether we make the new data look like DROID or whether we introduce a new dataset adapter.

### Lowest-friction path: make the new data look like DROID

If we export our own robot trajectories or sim rollouts into the same structure that `app/vjepa_droid/droid.py` expects, most of the training stack can stay unchanged.

Current loader expectations:

- one trajectory directory per episode
- a JSON metadata file in that directory
- `recordings/MP4/<camera>.mp4`
- `trajectory.h5`
- per-timestep robot state in Cartesian form:
  - `observation/robot_state/cartesian_position` with shape `[T, 6]`
  - `observation/robot_state/gripper_position` with shape `[T]`
- per-timestep camera extrinsics:
  - `observation/camera_extrinsics/<camera_name>_left`

If we preserve that contract, then the main things we would change are:

- generate new train/qual manifests for the new root directory
- point the run config at those manifests
- confirm the camera metadata key matches the chosen view, for example `left_mp4_path`
- confirm the videos are long enough for the configured `frames_per_clip` and `fps`
- regenerate qualitative splits with the same validation logic used for the DROID subset

This is the easiest path for both our own real-world robot data and offline simulation rollouts.

### Cleaner long-term path: add a new dataset adapter

If our data format is materially different, the cleaner option is to add a new dataset module instead of pretending everything is DROID.

In that case we would likely:

- add something like `app/vjepa_piper/dataset.py` or `app/vjepa_common/datasets/<new_source>.py`
- implement an `init_data(...)` path for the new dataset
- add a new config file rather than reusing the DROID config name
- keep the trainer and MPC code shared where possible

That gives us clearer ownership of robot-specific logic and avoids baking Piper or sim assumptions into the DROID loader.

### What has to stay semantically consistent

Regardless of storage format, the current training and planning code expects these semantic tensors:

- video clip:
  - shape `[C, T, H, W]` after transforms
- state trajectory:
  - shape `[T, 7]`
  - interpreted as `(x, y, z, rx, ry, rz, gripper)`
- action trajectory:
  - shape `[T-1, 7]`
  - interpreted as Cartesian deltas plus gripper delta
- extrinsics:
  - shape `[T, 6]`

This matters because the following code assumes those meanings directly:

- `DROIDVideoDataset.poses_to_diffs(...)`
- `compute_new_pose(...)`
- `cem(...)`
- the end-effector qualitative plots, which currently use `state[:, :2]` as XY

If our replacement dataset uses joint angles, joint velocities, torque commands, quaternion orientation, or a binary gripper command, we must either:

- preprocess it into this Cartesian 7D convention, or
- change the trainer/planner/runtime code to use a different state/action definition end to end

### What changes for our own real robot data

For data collected from the new arm, the likely changes are:

1. State/action conversion

- convert raw logs into Cartesian end-effector pose plus gripper state
- convert commanded actions into 7D deltas that match the current planner
- if the arm is logged in joint space only, decide whether to:
  - run forward kinematics during preprocessing and stay with Cartesian planning, or
  - refactor the planner/world-model interface to operate in joint space

2. Camera packaging

- export RGB videos to MP4
- choose one or more stable camera views
- write metadata keys that map those views to the saved MP4s

3. Time alignment

- synchronize video, robot state, and actions at the same timestep index
- resample if needed so the stored episode has a single consistent time base

4. Coordinate frames

- make sure pose conventions match the current code’s Euler-angle convention
- decide whether states should live in the world frame or camera frame
- if camera-frame conditioning is desired, provide valid extrinsics and turn on `camera_frame`

5. Robot-specific scaling and limits

- Piper/AgileX action ranges may differ a lot from Franka/DROID
- retune the CEM search scale and `maxnorm`
- check gripper semantics carefully because some systems log binary open/close while others log continuous width

6. Qualitative plotting

- if the new arm uses a different state layout, update the end-effector plotter and any metric that assumes XY in `state[:, :2]`

### What changes for simulation data

Simulation gives us two options.

Option 1: export offline rollouts and train exactly like this repo already does.

- write each simulated episode out as MP4 + state/action arrays
- package it into the DROID-like format or a new dataset adapter
- train offline exactly as we are doing now

Option 2: use simulation access for real rollout evaluation as well.

- add a separate evaluation loop that actually executes planned actions in the simulator
- log success rate, goal reach distance, and rollout videos from the simulator
- keep the current offline qualitative images, but supplement them with real control-time metrics

If simulator access exists, this second option is much better than the current purely offline planning diagnostics because it lets us measure whether the planner’s chosen actions actually solve tasks instead of only looking good in latent space.

### Specific code areas we would likely touch

If we move off DROID, these are the main files that would need attention:

- `app/vjepa_droid/droid.py`
  - replace or generalize the dataset loader
- `app/vjepa_droid/runpod.py`
  - add discovery, manifest generation, and dataset validation for the new source
- `configs/train/vitg16/*.yaml`
  - point to new manifests, camera views, fps, and clip settings
- `app/vjepa_droid/train.py`
  - mostly reusable, but update qualitative assumptions if state layout changes
- `app/vjepa_droid/mpc.py`
  - update the action parameterization if the new robot should not use the current Cartesian-delta planner
- preprocessing/export scripts
  - not yet fully built for Piper data, but we would want a dedicated export pipeline here rather than manual conversion

### Recommended approach for the Piper/AgileX data

For our own recent robot data, the best next step is probably:

1. Build a preprocessing/export script that converts the Piper logs into the current episode contract.
2. Keep the state/action representation Cartesian for the first pass so the current MPC and qualitative tooling keep working.
3. Store zeros for extrinsics if we do not want to use them yet and keep `use_extrinsics: false`.
4. Generate manifests and run a short smoke test exactly the same way we did for DROID.
5. Only after that works, decide whether we want a cleaner dedicated Piper dataset module.

That path minimizes risk and gets us to a first end-to-end Piper run fastest.

## The 9-Hour Experiment

### Experiment identity

- Config:
  - `configs/train/vitg16/droid-raw-subset-60gb-runpod.yaml`
- Run directory:
  - `/workspace/vjepa2/runs/droid/raw_subset_60gb_vitg16_256px_8f`
- WandB run:
  - `https://wandb.ai/yash21-dagade-duke-university/vjepa2-ac-play/runs/6gkt78un`

### What this run is testing

This is a single-H100 reproduction-style post-training run for V-JEPA2-AC on the DROID subset.

The purpose is not just to reduce training loss. It is to answer:

- Does the action-conditioned predictor adapt usefully from internet-scale pretraining to robot-arm interaction data?
- Do latent planning metrics improve as training progresses?
- Do planning rollouts become more aligned with demonstrated transitions?
- Is the end-to-end pipeline healthy enough to use as the basis for later Piper/AgileX arm training?

### Runtime details

The active 9-hour run was restarted from a safe checkpoint on **April 12, 2026** so the production run would switch from video/GIF artifacts to the new static planning-image path without losing training progress.

The current local launch command is:

```bash
python -m app.main --fname configs/train/vitg16/droid-raw-subset-60gb-runpod.yaml --devices cuda:0
```

The job is running detached in:

```bash
tmux attach -t vjepa2_ac_run
```

Expected automatic stop:

- Start window: **April 12, 2026 around 19:58 UTC**
- Stop window: **April 13, 2026 around 04:58 UTC**

## Verification Performed

The repo and run were checked in several ways.

### Test coverage executed

- Full suite:
  - `python -m unittest discover tests`
  - Result: `Ran 40 tests ... OK`
- Focused suites during iteration:
  - `tests.models.test_droid_mpc`
  - `tests.datasets.test_droid_runpod_utils`
  - `tests.datasets.test_download_droid_raw_subset`

### Static sanity checks

- `python -m compileall app/vjepa_droid/train.py`
- `python -m compileall app/vjepa_droid/runpod.py app/vjepa_droid/tools/download_droid_raw_subset.py`

### Runtime/ops checks

- Confirmed H100 training process is active.
- Confirmed WandB run is live and advancing.
- Confirmed step-regression warnings are gone after the resume fix.
- Confirmed the qual manifest now has `8` valid trajectories.
- Confirmed planning preview artifacts exist on disk and upload successfully to WandB.

## Cleanup Performed

Cleanup that was intentionally done during this pass:

- Removed temporary debug artifacts used while diagnosing the preview pipeline.
- Removed the temporary media-repair helper that was no longer needed after integrating the fix directly into the trainer.
- Removed `app/vjepa_droid/tools/__pycache__` so stale bytecode did not linger in the repo tree.

## Notes

- The training manifest still contains short videos. Those are skipped dynamically by the dataset loader. This is acceptable for the current run, though filtering them out globally could further reduce loader churn in a future cleanup pass.
- The qualitative manifest is now validated, so future preview snapshots should use a full valid set for the current planning visualization path.
- The current planner optimizes translation plus gripper only. If arm-orientation planning becomes important for downstream robot transfer, the next major improvement should be extending the planner search space beyond the current 4D condensed action parameterization.
