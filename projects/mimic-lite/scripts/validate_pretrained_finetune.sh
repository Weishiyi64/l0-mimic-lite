#!/usr/bin/env bash
# Reproduce docs/beginner/pretrained-finetune.md using the active_adaption environment.
set -euo pipefail
show_help() {
  cat <<'EOF'
Usage: bash projects/mimic-lite/scripts/validate_pretrained_finetune.sh [options]
CLI options override environment variables; otherwise built-in defaults apply.
  --task TASK                 TASK=tracking-act-0003-l0 (default EXP selection only)
  --dataset-root PATH         L0_DATASET_ROOT=<repo>/dataset
  --base-pt PATH              BASE_PT; otherwise initialization PT from configs/finetune.yaml
  --exp PATH                  EXP=<repo>/projects/mimic-lite/experiments/<date>_<task>_finetune
  --gpu ID                    GPU_ID=0 (one physical GPU index or UUID)
  --min-free-gpu-mb N          MIN_FREE_GPU_MB=4096 (MiB required before each GPU stage)
  --seed N                    SEED=42
  --conda-sh PATH              CONDA_SH=/home/luvbot/miniconda3/etc/profile.d/conda.sh
  --conda-env NAME             CONDA_ENV=active_adaption
  --tuned-pt PATH              TUNED_PT=$EXP/train/checkpoint_latest.pt
  --checkpoint latest|best|last  Select EXP/train/checkpoint_<kind>.pt;
                               overrides TUNED_PT env, exclusive with --tuned-pt
  --print-config              Print selected settings without activation or launch
  --overwrite                 Remove previous validation outputs in EXP and rerun;
                              preserves train/configs; exclusive with --plots-only
  --plots-only                Create CSV and figures without GPU validation
  --no-plots                  Skip reports and TensorBoard log reads (no logs required)
  --plot-window N             Causal curve smoothing, default 11 updates
  --plot-output PATH          Output directory, default EXP/analysis
  --plot-pdf                  Also render vector PDFs
  -h, --help                  Show help
Validation task and motion come from the experiment's configs/preparation.json.
EOF
}
PRINT_CONFIG=false
PLOTS_ONLY=false
SKIP_PLOTS=false
PLOT_PDF=false
OVERWRITE=false
CHECKPOINT_KIND=""
TUNED_PT_CLI=false
export PLOT_WINDOW="${PLOT_WINDOW:-11}" PLOT_OUTPUT="${PLOT_OUTPUT:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) show_help; exit 0 ;;
    --print-config) PRINT_CONFIG=true; shift; continue ;;
    --overwrite) OVERWRITE=true; shift; continue ;;
    --plots-only) PLOTS_ONLY=true; shift; continue ;;
    --no-plots) SKIP_PLOTS=true; shift; continue ;;
    --plot-pdf) PLOT_PDF=true; shift; continue ;;
    --task) setting=TASK ;;
    --dataset-root) setting=L0_DATASET_ROOT ;;
    --base-pt) setting=BASE_PT ;;
    --exp) setting=EXP ;;
    --gpu) setting=GPU_ID ;;
    --min-free-gpu-mb) setting=MIN_FREE_GPU_MB ;;
    --seed) setting=SEED ;;
    --conda-sh) setting=CONDA_SH ;;
    --conda-env) setting=CONDA_ENV ;;
    --tuned-pt) setting=TUNED_PT; TUNED_PT_CLI=true ;;
    --checkpoint) setting=CHECKPOINT_KIND ;;
    --plot-window) setting=PLOT_WINDOW ;;
    --plot-output) setting=PLOT_OUTPUT ;;
    *) echo "Unknown option: $1; use --help." >&2; exit 2 ;;
  esac
  [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || {
    echo "Missing value for $1" >&2; exit 2;
  }
  printf -v "$setting" '%s' "$2"
  export "$setting"
  shift 2
done
if "$OVERWRITE" && "$PLOTS_ONLY"; then
  echo 'Cannot combine --overwrite with --plots-only.' >&2; exit 2
fi
if [[ -n "$CHECKPOINT_KIND" ]]; then
  case "$CHECKPOINT_KIND" in
    latest|best|last) ;;
    *) echo '--checkpoint must be latest, best, or last.' >&2; exit 2 ;;
  esac
  if "$TUNED_PT_CLI"; then
    echo 'Cannot combine --checkpoint with --tuned-pt.' >&2; exit 2
  fi
fi
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$ROOT"
# Edit these defaults here or override them with environment variables / CLI.
BASE_PT_EXPLICIT="${BASE_PT:+true}"
export ROOT TASK="${TASK:-tracking-act-0003-l0}"
export L0_DATASET_ROOT="${L0_DATASET_ROOT:-$ROOT/dataset}"
export BASE_PT="${BASE_PT:-$ROOT/checkpoints/base_o47xcbco/checkpoint_10000.pt}"
RUN_LABEL="${TASK#tracking-}"
RUN_LABEL="${RUN_LABEL%-l0}"
export EXP="${EXP:-$ROOT/projects/mimic-lite/experiments/$(date +%Y%m%d)_${RUN_LABEL^^}_finetune}"
export SEED="${SEED:-42}" GPU_ID="${GPU_ID:-0}"
export MIN_FREE_GPU_MB="${MIN_FREE_GPU_MB:-4096}"
export CFG="$EXP/configs"
[[ "$EXP" == /* && "$L0_DATASET_ROOT" == /* && "$BASE_PT" == /* ]] || {
  echo 'EXP, L0_DATASET_ROOT and BASE_PT must be absolute paths.' >&2; exit 2;
}
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'SEED must be a nonnegative integer.' >&2; exit 2; }
[[ "$MIN_FREE_GPU_MB" =~ ^[1-9][0-9]*$ ]] || {
  echo 'MIN_FREE_GPU_MB must be a positive integer in MiB.' >&2; exit 2;
}
if [[ -n "$CHECKPOINT_KIND" ]]; then
  export TUNED_PT="$EXP/train/checkpoint_${CHECKPOINT_KIND}.pt"
else
  export TUNED_PT="${TUNED_PT:-$EXP/train/checkpoint_latest.pt}"
fi
if "$PRINT_CONFIG"; then
  for setting in TASK L0_DATASET_ROOT BASE_PT EXP GPU_ID MIN_FREE_GPU_MB SEED TUNED_PT PLOT_WINDOW PLOT_OUTPUT OVERWRITE SKIP_PLOTS PLOTS_ONLY; do
    printf '%s=%q\n' "$setting" "${!setting}"
  done
  exit 0
fi
printf 'Validation options: exp=%s checkpoint=%s skip_plots=%s overwrite=%s\n' "$EXP" "$TUNED_PT" "$SKIP_PLOTS" "$OVERWRITE"
if [[ -n "$CHECKPOINT_KIND" && ! -s "$TUNED_PT" ]]; then
  echo "Selected checkpoint is missing or empty: $TUNED_PT (no fallback)." >&2
  exit 2
fi
# L0_TB_PLOT_HOOK_V1: CPU-only report mode bypasses GPU preflight.
if "$PLOTS_ONLY"; then
  if "$SKIP_PLOTS"; then
    echo "Cannot combine --plots-only with --no-plots" >&2; exit 2
  fi
  set +u
  source "${CONDA_SH:-/home/luvbot/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${CONDA_ENV:-active_adaption}"
  set -u
  plot_args=(--exp "$EXP" --tuned-pt "$TUNED_PT" --smooth-window "$PLOT_WINDOW" --require-config)
  [[ -z "$PLOT_OUTPUT" ]] || plot_args+=(--output "$PLOT_OUTPUT")
  if "$PLOT_PDF"; then plot_args+=(--pdf); fi
  python "$ROOT/projects/mimic-lite/scripts/plot_pretrained_finetune.py" "${plot_args[@]}"
  exit 0
fi

# Also serialize direct invocations with batch workers targeting this directory.
# The dispatcher separately locks the source when validating in a recovery dir.
exec {validation_lock_fd}>"$EXP/.validate.lock"
if ! flock -n "$validation_lock_fd"; then
  echo "Another validation process holds the lock: $EXP" >&2; exit 75
fi

export MODEL="$ROOT/l0_v5_description/mjcf/l0.xml"
export SIM_MODEL="$ROOT/l0_v5_description/mjcf/l0.xml"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MIMIC_LITE_LOCAL_ASSETS_ONLY=1
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU_ID"
# Conda activation scripts may reference unset variables.
set +u
source "${CONDA_SH:-/home/luvbot/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-active_adaption}"
set -u
test -s "$(readlink -f "$(command -v python)")"
python --version
python - <<'PYTHON'
import sys, torch, mujoco, mjlab, warp, hydra, onnx, onnxruntime
print('Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
print('MuJoCo:', mujoco.__version__)
assert torch.cuda.is_available(), 'MJLab requires CUDA'
PYTHON
aa-discover-projects
aa-project enable mimic_lite

check_gpu() {
  nvidia-smi || return 1
  local gpu_uuid free_mb
  gpu_uuid=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader) || return 1
  [[ "$gpu_uuid" == GPU-* && "$gpu_uuid" != *$'\n'* ]] || {
    echo 'GPU_ID must select one physical GPU.' >&2; return 1;
  }
  free_mb=$(nvidia-smi -i "$gpu_uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
  free_mb="${free_mb//[[:space:]]/}"
  [[ "$free_mb" =~ ^[0-9]+$ ]] || {
    echo "Cannot read free GPU memory: $free_mb; launch stopped." >&2; return 1;
  }
  if (( 10#$free_mb < MIN_FREE_GPU_MB )); then
    echo "GPU $CUDA_VISIBLE_DEVICES has ${free_mb} MiB free; validation requires ${MIN_FREE_GPU_MB} MiB; launch stopped." >&2
    return 1
  fi
  echo "GPU $CUDA_VISIBLE_DEVICES has ${free_mb} MiB free (minimum ${MIN_FREE_GPU_MB} MiB); validation may share the GPU with existing compute jobs."
}

check_checkpoint() {
  python - "$1" <<'PYTHON'
import sys, torch
from collections.abc import Mapping
state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
assert 'policy' in state and 'cfg' in state
count = 0
def check(value):
    global count
    if isinstance(value, torch.Tensor):
        count += 1
        assert torch.isfinite(value).all(), 'checkpoint contains NaN/Inf'
    elif isinstance(value, Mapping):
        for v in value.values(): check(v)
    elif isinstance(value, (list, tuple)):
        for v in value: check(v)
check(state['policy'])
assert count > 0
print('FINITE_CHECKPOINT_PASS', sys.argv[1], count)
PYTHON
}

# Prepared provenance is authoritative for validation, including another task's data.
export TASK MOTION_NPZ BASE_PT
TASK=$(python - "$CFG/preparation.json" <<'PYTHON'
import json, sys
print(json.load(open(sys.argv[1]))['task'])
PYTHON
)
echo "Validation task (prepared): $TASK"
MOTION_NPZ=$(python - "$CFG/preparation.json" <<'PYTHON'
import json, sys
print(json.load(open(sys.argv[1]))['motion'])
PYTHON
)
if [[ -z "$BASE_PT_EXPLICIT" ]]; then
BASE_PT=$(python - "$CFG/finetune.yaml" <<'PYTHON'
import sys
from omegaconf import OmegaConf
print(OmegaConf.load(sys.argv[1]).checkpoint_path)
PYTHON
)
fi
for file in "$BASE_PT" "$TUNED_PT" "$MOTION_NPZ" "$CFG/evaluation.yaml" "$MODEL" "$SIM_MODEL"; do
  test -s "$file"
done
if "$OVERWRITE"; then
  # Check inputs and GPU admission before removing any existing results.
  check_checkpoint "$TUNED_PT"
  check_gpu
  echo "Replacing validation outputs in $EXP"
  python "$ROOT/projects/mimic-lite/scripts/experiment_state.py" reset-validation --exp "$EXP"
fi
for run in evaluation play_base play_tuned export onnx/policy.onnx bundle; do
  # An earlier GPU preflight failure may have left an empty evaluation directory.
  if [[ "$run" == evaluation && -d "$EXP/$run" && -z "$(find "$EXP/$run" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    continue
  fi
  [[ ! -e "$EXP/$run" ]] || { echo "Existing $EXP/$run; use --overwrite to replace validation outputs or use a new EXP." >&2; exit 1; }
done
mkdir -p "$EXP/records" "$EXP/videos" "$EXP/onnx"
# Freeze the selected file once; latest may move while another run is training.
TUNED_PT=$(readlink -f -- "$TUNED_PT")
BASE_PT=$(readlink -f -- "$BASE_PT")
state_args=(--exp "$EXP" --tuned-pt "$TUNED_PT" --base-pt "$BASE_PT" --seed "$SEED" --plot-window "$PLOT_WINDOW")
if "$SKIP_PLOTS"; then state_args+=(--no-plots); fi
if "$PLOT_PDF"; then state_args+=(--plot-pdf); fi
python "$ROOT/projects/mimic-lite/scripts/experiment_state.py" begin "${state_args[@]}"
if ! "$SKIP_PLOTS"; then
  plot_args=(--exp "$EXP" --tuned-pt "$TUNED_PT" --smooth-window "$PLOT_WINDOW" --require-config)
  [[ -z "$PLOT_OUTPUT" ]] || plot_args+=(--output "$PLOT_OUTPUT")
  if "$PLOT_PDF"; then plot_args+=(--pdf); fi
  python "$ROOT/projects/mimic-lite/scripts/plot_pretrained_finetune.py" "${plot_args[@]}"
else
  echo 'Training plots disabled (--no-plots); TensorBoard logs are not required.'
fi
check_checkpoint "$TUNED_PT"
SECONDS_TO_RENDER=$(python - <<'PY'
import os, numpy as np
with np.load(os.environ['MOTION_NPZ'], allow_pickle=False) as z:
    print(len(z['qpos']) / 50.0)
PY
)
for TAG in base tuned; do
  if [ "$TAG" = base ]; then PT="$BASE_PT"; else PT="$TUNED_PT"; fi
  check_gpu
  python projects/mimic-lite/scripts/eval.py \
    --config-path "$CFG" --config-name evaluation \
    checkpoint_path="$PT" seed="$SEED" ++strict_checkpoint_loading=true \
    eval_output="$EXP/evaluation/${TAG}_rollout.pt" \
    eval_summary_output="$EXP/evaluation/${TAG}_summary.json" \
    hydra.run.dir="$EXP/evaluation/${TAG}_run" \
    2>&1 | tee "$EXP/records/${TAG}_eval.log"

  check_gpu
  python projects/mimic-lite/scripts/play.py \
    --config-path "$CFG" --config-name evaluation \
    checkpoint_path="$PT" task.num_envs=1 seed="$SEED" ++strict_checkpoint_loading=true \
    app.enable_cameras=true task.enable_cameras=true \
    render_seconds="$SECONDS_TO_RENDER" ++render_path="$EXP/videos/${TAG}_play.mp4" \
    hydra.run.dir="$EXP/play_${TAG}" \
    2>&1 | tee "$EXP/records/${TAG}_play.log"
done

if command -v ffmpeg >/dev/null 2>&1; then
ffmpeg -i "$EXP/videos/base_play.mp4" -i "$EXP/videos/tuned_play.mp4" \
  -filter_complex '[0:v][1:v]hstack=inputs=2[v]' -map '[v]' \
  -an -shortest "$EXP/videos/base_vs_tuned.mp4"
else
  echo "ffmpeg unavailable; skipping side-by-side video."
fi
export EXPORT_SUFFIX="${TASK}-$(date +%Y%m%d%H%M%S)-$$"
check_gpu
python projects/mimic-lite/scripts/play.py \
  --config-path "$CFG" --config-name evaluation \
  checkpoint_path="$TUNED_PT" task.num_envs=1 seed="$SEED" ++strict_checkpoint_loading=true \
  export_policy=true export_only=true ++export_name_suffix="$EXPORT_SUFFIX" \
  hydra.run.dir="$EXP/export" \
  2>&1 | tee "$EXP/records/export.log"

export POLICY_SOURCE
POLICY_SOURCE=$(python - <<'PYTHON'
import os
from pathlib import Path
from omegaconf import OmegaConf
cfg = OmegaConf.load(Path(os.environ['CFG']) / 'evaluation.yaml')
folder = Path(os.environ['ROOT']) / 'projects/mimic-lite/scripts/exports' / cfg.task.name
paths = list(folder.glob(f"policy-*-{os.environ['EXPORT_SUFFIX']}.onnx"))
assert len(paths) == 1, f'Expected one new export: {paths}'
print(paths[0])
PYTHON
)
test -s "$POLICY_SOURCE"
test -s "${POLICY_SOURCE%.onnx}.yaml"
printf '%s\n' "$POLICY_SOURCE" > "$EXP/records/policy_source.txt"
python - <<'PY'
import os, shutil
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
src = Path(os.environ['POLICY_SOURCE'])
dst = Path(os.environ['EXP']) / 'onnx/policy.onnx'
model = onnx.load(str(src))
assert {v.name for v in model.graph.input} in (
    {'policy', 'command'}, {'policy', 'command_short'}
), '只接受标准双输入 actor'
for v in list(model.graph.input) + list(model.graph.value_info):
    if v.name == 'command_short': v.name = 'command'
for node in model.graph.node:
    for i, name in enumerate(node.input):
        if name == 'command_short': node.input[i] = 'command'
onnx.checker.check_model(model)
onnx.save(model, str(dst))
shutil.copy2(src.with_suffix('.yaml'), dst.with_suffix('.yaml'))
a = ort.InferenceSession(str(src), providers=['CPUExecutionProvider'])
b = ort.InferenceSession(str(dst), providers=['CPUExecutionProvider'])
shapes = {v.name: v.shape for v in b.get_inputs()}
assert shapes == {'policy': [399], 'command': [240]}, shapes
assert [(v.name, v.shape) for v in b.get_outputs()] == [('action', [21])]
rng = np.random.default_rng(42)
for _ in range(32):
    feed = {v.name: rng.standard_normal(v.shape).astype(np.float32) for v in a.get_inputs()}
    adapted = {('command' if k == 'command_short' else k): v for k, v in feed.items()}
    old, new = a.run(None, feed)[0], b.run(None, adapted)[0]
    assert new.shape == (21,) and np.isfinite(new).all()
    np.testing.assert_array_equal(old, new)
print('POLICY_INPUT_ALIAS_PARITY_PASS')
PY

python projects/mimic-lite/scripts/deploy/export_motion_to_onnx.py \
  --motion-file "$MOTION_NPZ" --model "$MODEL" --target-fps 50 \
  --output-path "$EXP/onnx/reference_motion.onnx"

export MIMIC_LITE_PYTHON="$(command -v python)"
export BUNDLE="$EXP/bundle"
bash projects/mimic-lite/scripts/deploy/prepare_monolithic_deploy.sh \
  "$EXP/onnx/policy.onnx" "$EXP/onnx/reference_motion.onnx" "$BUNDLE"

python - "$EXP/onnx/policy.yaml" "$BUNDLE/rl_config.yaml" <<'PY'
import re, sys, yaml
import numpy as np
with open(sys.argv[1]) as f: source = yaml.safe_load(f)
with open(sys.argv[2]) as f: deployed = yaml.safe_load(f)['RobotCfg']
names = deployed['joint_order_isaac']
assert names == source['joint_names_simulation']
policy_names = source['policy_joint_names']
np.testing.assert_allclose(deployed['action_scale'],
    [source['action_scale'][policy_names.index(n)] for n in names], atol=1e-6)
for src_key, dst_key in [('joint_kp', 'kps'), ('joint_kd', 'kds')]:
    expected = []
    for name in names:
        matches = [v for pattern, v in source[src_key].items() if re.fullmatch(pattern, name)]
        assert len(matches) == 1, (name, matches)
        expected.append(matches[0])
    np.testing.assert_allclose(deployed[dst_key], expected, atol=1e-6, rtol=1e-6,
                               err_msg=f'{src_key} differs between native export and deployment')
expected_default = []
for name in names:
    matches = [v for pattern, v in source['default_joint_pos'].items() if re.fullmatch(pattern, name)]
    assert len(matches) == 1, (name, matches)
    expected_default.append(matches[0])
np.testing.assert_allclose(deployed['default_joint_angles'], expected_default, atol=1e-6)
np.testing.assert_allclose(1 / deployed['policy_frequency'], source['control_dt'], atol=1e-9)
np.testing.assert_allclose(1 / deployed['lowlevel_frequency'], source['physics_dt'], atol=1e-9)
np.testing.assert_allclose(deployed['physics_dt'], source['physics_dt'], atol=1e-9)
assert deployed['robot_asset'] == source['robot_asset']
print('PD_AND_ACTION_SCALE_PASS')
PY

DURATION=$(python - "$BUNDLE/native_motion_deploy.onnx" <<'PY'
import onnx, sys
metadata = {p.key: p.value for p in onnx.load(sys.argv[1]).metadata_props}
print(metadata['duration_s'])
PY
)
check_gpu
bash projects/mimic-lite/scripts/deploy/sim2sim.sh deploy \
  --policy "$BUNDLE/policy.onnx" --config "$BUNDLE/rl_config.yaml" \
  --reference-motion "$BUNDLE/native_motion_deploy.onnx" \
  --model "$SIM_MODEL" --duration "$DURATION" \
  --physics-dt 0.005 --action-delay 0 --action-alpha 1 \
  --tn-motor --seed "$SEED" --no-randomization --headless --no-realtime \
  --record --record-path "$EXP/videos/${TASK}_sim2sim_ghost.mp4" \
  --record-width 1280 --record-height 720 \
  --reference-ghost --reference-ghost-color 0.15 0.75 1.0 0.35 \
  2>&1 | tee "$EXP/records/sim2sim.log"

python "$ROOT/projects/mimic-lite/scripts/experiment_state.py" finish "${state_args[@]}"
printf "Validation artifacts: %s\nReview metrics and videos before accepting motion quality.\n" "$EXP"
