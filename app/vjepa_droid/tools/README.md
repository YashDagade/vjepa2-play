## Droid Runpod Tools

### `download_droid_raw_subset`

Materializes a preselected Droid raw subset from `selected_episodes.json` without rerunning subset selection.

Required arguments:

- `--selection-json`
- `--output-root`

Optional arguments:

- `--workers`
- `--manifests-dir`
- `--qual-count`
- `--seed`
- `--verify-only`
- `--overwrite`

Example:

```bash
python -m app.vjepa_droid.tools.download_droid_raw_subset \
  --selection-json /workspace/datasets/droid_raw_subset_60gb/selected_episodes.json \
  --output-root /workspace/datasets/droid_raw_subset_60gb \
  --workers 16 \
  --qual-count 8 \
  --seed 239
```

Behavior:

- downloads each file from `https://storage.googleapis.com/gresearch/<object_name>`
- writes files under `OUTPUT_ROOT/<relative_path>`
- skips files whose size already matches
- regenerates `manifests/droid_train_paths.csv` and `manifests/droid_qual_paths.csv`
- writes `download_integrity_summary.json`

### Other helpers

- `make_droid_manifests`: regenerate manifests from an already-downloaded Droid root
- `probe_single_gpu`: benchmark local single-H100 dataloader/model settings
- `cleanup_runpod_artifacts`: remove generated smoke-test artifacts before a real run
