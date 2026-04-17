## V-JEPA2 AC Runpod Workflow

This repo is set up to reproduce the V-JEPA 2-AC post-training recipe on a single H100 using the preselected 60GB Droid raw subset. The intended initialization checkpoint is already present at `/workspace/vjepa2/checkpoints/vitg.pt`.

### 1. Bootstrap the fresh Runpod machine

```bash
cd /workspace/vjepa2
pip install -r requirements.txt
pip install -e .
```

Quick import audit:

```bash
python - <<'PY'
import importlib.util
mods = [
    "decord", "pandas", "h5py", "cv2", "submitit", "iopath", "einops",
    "beartype", "timm", "transformers", "peft", "webdataset", "fire",
    "box", "skimage", "ftfy", "wandb"
]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
print("missing:", missing)
PY
```

### 2. Export the run environment

```bash
export RUN_DIR=/workspace/vjepa2/runs
export DROID_SUBSET_ROOT=/workspace/datasets/droid_raw_subset_60gb
export VJEPA2_CKPT_DIR=/workspace/vjepa2/checkpoints
```

### 3. Materialize the preselected 60GB Droid subset

The selection files already live in `/workspace/datasets/droid_raw_subset_60gb`:

- `selected_episodes.json`
- `subset_selection_summary.json`

Download the actual episode files, validate them, and generate manifests:

```bash
python -m app.vjepa_droid.tools.download_droid_raw_subset \
  --selection-json /workspace/datasets/droid_raw_subset_60gb/selected_episodes.json \
  --output-root /workspace/datasets/droid_raw_subset_60gb \
  --workers 16 \
  --qual-count 8 \
  --seed 239
```

Artifacts written under `DROID_SUBSET_ROOT`:

- `download_integrity_summary.json`
- `manifests/droid_train_paths.csv`
- `manifests/droid_qual_paths.csv`
- all downloaded episode directories under `<lab>/<success_or_failure>/<date>/<episode>/...`

### 4. Smoke-check the training config

Run a short local validation before the long job:

```bash
python -m app.main \
  --fname configs/train/vitg16/droid-raw-subset-60gb-runpod.yaml \
  --devices cuda:0
```

The Runpod config keeps the paper-aligned AC setup and changes only:

- the dataset to the preselected 60GB subset
- local launch on a single H100
- half-hour qualitative preview logging to disk and to WandB

### 5. Launch the 9-hour detached training run

```bash
mkdir -p "$RUN_DIR/droid/raw_subset_60gb_vitg16_256px_8f"
tmux new-session -d -s vjepa2_ac_run \
  "cd /workspace/vjepa2 && \
   export RUN_DIR=$RUN_DIR DROID_SUBSET_ROOT=$DROID_SUBSET_ROOT VJEPA2_CKPT_DIR=$VJEPA2_CKPT_DIR PYTHONUNBUFFERED=1 && \
   python -m app.main --fname configs/train/vitg16/droid-raw-subset-60gb-runpod.yaml --devices cuda:0 \
   > $RUN_DIR/droid/raw_subset_60gb_vitg16_256px_8f/launcher.log 2>&1"
```

Useful monitoring commands:

```bash
tmux ls
tmux capture-pane -pt vjepa2_ac_run | tail -n 40
tail -f /workspace/vjepa2/runs/droid/raw_subset_60gb_vitg16_256px_8f/launcher.log
```

### 6. What gets logged

Training outputs under `RUN_DIR/droid/raw_subset_60gb_vitg16_256px_8f`:

- `latest.pt` plus timestamped 30-minute checkpoints, keeping the newest 3
- `trainer_state.pt`
- `log_r0.csv`
- `qualitative/*.json`
- `qualitative/*.npz`
- `qualitative/*_preview.mp4`

Qualitative logging runs every 30 minutes and records:

- preview MP4s
- latent teacher-forced loss
- latent autoregressive loss
- planned action sequences from CEM
- latent planning score `planning_goal_l1`
