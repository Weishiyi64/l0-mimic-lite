#!/usr/bin/env python3
"""Isolated tests using a fake validator/GPU; never starts a real GPU job."""
import json
import os
import signal
import sys
import fcntl
import subprocess
import tempfile
import time
from pathlib import Path

SCRIPT = Path(__file__).parent / "validate_all_pretrained_finetune.sh"

def run_case(name, fn):
    print(f"TEST {name} ...", flush=True)
    fn()
    print(f"  PASS {name}", flush=True)


def fixture():
    tmp = tempfile.TemporaryDirectory(prefix='test-validate-all-')
    root = Path(tmp.name) / 'repo'
    scripts = root / 'projects/mimic-lite/scripts'
    scripts.mkdir(parents=True)
    script = scripts / SCRIPT.name
    script.write_text(SCRIPT.read_text().replace('POLL_SECONDS=3','POLL_SECONDS=1'))
    script.chmod(0o755)
    (scripts / 'experiment_state.py').write_text((SCRIPT.parent / 'experiment_state.py').read_text())
    validator = scripts / 'validate_pretrained_finetune.sh'
    validator.write_text('''#!/usr/bin/env bash
# Supports --no-plots
set -Eeuo pipefail
EXP=""; GPU=""; MIN=""; SEED=42; WINDOW=11; PLOTS=true; PDF=false; CHECKPOINT=latest; OVERWRITE=false
while (( $# )); do
  case "$1" in
   --exp) EXP="$2"; shift 2;;
   --gpu) GPU="$2"; shift 2;;
   --min-free-gpu-mb) MIN="$2"; shift 2;;
   --no-plots) PLOTS=false; shift;;
   --seed) SEED="$2"; shift 2;;
   --plot-window) WINDOW="$2"; shift 2;;
   --plot-pdf) PDF=true; shift;;
   --checkpoint) CHECKPOINT="$2"; shift 2;;
   --overwrite) OVERWRITE=true; shift;;
   *) echo "BAD ARG $1" >&2; exit 7;;
  esac
done
[[ "$MIN" == 4096 && -n "$GPU" && -s "$EXP/configs/preparation.json" ]]
if "$OVERWRITE"; then
  python3 "$(dirname "$0")/experiment_state.py" reset-validation --exp "$EXP"
fi
if [[ -f "$EXP/force_fail" ]]; then echo forced_error; exit 14; fi
mkdir -p "$EXP/evaluation" "$EXP/bundle" "$EXP/records" "$EXP/videos"
state_args=(--exp "$EXP" --seed "$SEED" --plot-window "$WINDOW")
if [[ "$CHECKPOINT" != latest ]]; then state_args+=(--checkpoint "$CHECKPOINT"); fi
if ! "$PLOTS"; then state_args+=(--no-plots); fi
if "$PDF"; then state_args+=(--plot-pdf); fi
python3 "$(dirname "$0")/experiment_state.py" begin "${state_args[@]}"
if [[ -n "${TIMINGS_OUT:-}" ]]; then echo "START $(date +%s.%N) $EXP $GPU" >> "$TIMINGS_OUT"; fi
if [[ -n "${MOCK_PID_FILE:-}" ]]; then echo "$$" > "$MOCK_PID_FILE"; fi
sleep "${MOCK_SLEEP:-0.2}"
for f in evaluation/base_summary.json evaluation/tuned_summary.json; do echo '{}' > "$EXP/$f"; done
for f in bundle/policy.onnx bundle/motion.onnx bundle/rl_config.yaml; do echo OK > "$EXP/$f"; done
{ echo SIM2SIM_PASS; echo root_position_rmse_m=0.1; echo video=video.mp4; } > "$EXP/records/sim2sim.log"
echo FRAME > "$EXP/videos/motion_sim2sim_ghost.mp4"
if "$PLOTS"; then mkdir -p "$EXP/analysis"; echo '{}' > "$EXP/analysis/analysis_summary.json"; fi
if [[ ! -e "$EXP/force_no_manifest" ]]; then python3 "$(dirname "$0")/experiment_state.py" finish "${state_args[@]}"; fi
if [[ -n "${TIMINGS_OUT:-}" ]]; then echo "DONE $(date +%s.%N) $EXP $GPU" >> "$TIMINGS_OUT"; fi
echo "VALIDATE_PASS $EXP"
''')
    validator.chmod(0o755)
    fake_bin = Path(tmp.name) / 'fake-bin'
    fake_bin.mkdir()
    nvidia = fake_bin / 'nvidia-smi'
    nvidia.write_text('''#!/usr/bin/env bash
if [[ "${FAKE_GPU_FORBIDDEN:-0}" == 1 ]]; then echo 'GPU must not be queried' >&2; exit 99; fi
if [[ "$*" == *"--query-gpu=memory.free"* ]]; then
   printf '%s\\n' "${FAKE_GPU_FREE_MB:-24576}"
elif [[ "$*" == *"--query-gpu=uuid"* ]]; then
   for ((i=1;i<=$#;i++)); do
     if [[ "${!i}" == '-i' ]]; then
       next=$((i+1)); echo "GPU-000-${!next}"; exit 0
     fi
   done
   echo 'GPU-000-unknown'
else
   echo "NVIDIA GPU stub"
fi
''')
    nvidia.chmod(0o755)
    exp_root = root / 'projects/mimic-lite/experiments'
    exp_root.mkdir()
    env=os.environ.copy()
    env['PATH']=str(fake_bin)+os.pathsep+str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
    env['MOCK_SLEEP']='0.1'
    env['MIMIC_LITE_GPU_LOCK_DIR']=str(Path(tmp.name)/'gpu-locks')
    return tmp, script, exp_root, env


def add(exp_root, relative, task="tracking-act-0002-l0", valid=True):
    exp=exp_root / relative
    cfg=exp / 'configs'; cfg.mkdir(parents=True)
    base = exp_root / 'base.pt'; base.write_text('base')
    motion = exp_root / 'motion.npz'; motion.write_text('motion')
    (cfg / 'preparation.json').write_text(json.dumps({'task': task, 'motion':str(motion)}))
    (cfg / 'finetune.yaml').write_text('checkpoint_path: '+str(base)+'\n')
    (cfg / 'evaluation.yaml').write_text('task: demo\n')
    (exp / 'train').mkdir()
    if valid:
        (exp / 'train/checkpoint_latest.pt').write_text('tuned')
    return exp


def cmd(script, root, env, *args, ok=True):
    result=subprocess.run(['bash',str(script),'--experiments-dir',str(root),*args],capture_output=True,text=True,env=env,timeout=45)
    if ok and result.returncode:
        raise AssertionError(f"Unexpected rc={result.returncode}\nSTDOUT {result.stdout}\nSTDERR {result.stderr}")
    return result


def test_dryrun():
    t,s,r,e=fixture()
    with t:
        add(r,'batch_1/act2')
        x=add(r,'batch_1/act3', 'tracking-act-0003-l0')
        (x/'evaluation').mkdir()
        (x/'evaluation/past').write_text('partial')
        add(r,'batch_2/invalid',valid=False)
        res=cmd(s,r,e,'--dry-run')
        assert 'PENDING' in res.stdout and 'PARTIAL' in res.stdout
        assert 'INVALID' in res.stderr and 'Detected: 2 valid' in res.stdout
        assert not (r/'.validate_all_runs').exists()


def test_serial_and_skip():
    t,s,r,e=fixture()
    with t:
        x=add(r,'batch_emotions/calm/motion', 'tracking-emotion-calm-motion-l0')
        y=add(r,'batch_1/action 3','tracking-act-0003-l0')
        res=cmd(s,r,e,'--jobs','1')
        assert 'PASSED=2' in res.stdout, res.stdout
        assert (x/'bundle/policy.onnx').is_file() and (y/'bundle/policy.onnx').is_file()
        assert (x/'records/.validate_all_success').is_file()
        e['FAKE_GPU_FORBIDDEN']='1'
        re=cmd(s,r,e,'--jobs','1')
        assert 'skipped=2' in re.stdout, re.stdout
        assert 'No pending validations' in re.stdout


def test_auto_multi_gpu_and_one_gpu():
    t,s,r,e=fixture()
    with t:
        for i in range(4): add(r,f'batch_1/action_{i}', f'tracking-act-000{i+2}-l0')
        timing=Path(t.name)/'timings.log'; e['TIMINGS_OUT']=str(timing); e['MOCK_SLEEP']='1.8'
        began=time.monotonic()
        res=cmd(s,r,e,'--jobs','auto','--gpus','0','--reserve-mb','4096')
        delta=time.monotonic()-began
        assert 'Max concurrent validators: 2' in res.stdout,res.stdout
        assert 'PASSED=4' in res.stdout, (res.stdout,res.stderr)
        assert delta < 7.8, delta
        events=timing.read_text().splitlines()
        starts=[float(x.split()[1]) for x in events if x.startswith('START ')]
        dones=[float(x.split()[1]) for x in events if x.startswith('DONE ')]
        assert min(dones) > sorted(starts)[1],events


def test_two_gpus():
    t,s,r,e=fixture()
    with t:
        for i in range(4): add(r, f'batch_{i}',f'tracking-act-000{i+2}-l0')
        timing=Path(t.name)/'timings.log'; e['TIMINGS_OUT']=str(timing); e['MOCK_SLEEP']='1.8'
        res=cmd(s,r,e,'--jobs','auto','--gpus','0,1')
        assert 'Max concurrent validators: 4' in res.stdout, res.stdout
        assert 'PASSED=4' in res.stdout,(res.stdout,res.stderr)
        starts=[x for x in timing.read_text().splitlines() if x.startswith('START ')]
        gpus={x.split()[-1] for x in starts}
        assert gpus == {'0','1'}, starts


def test_interrupt_kills_worker_group():
    t,s,r,e=fixture()
    with t:
        add(r,'slow')
        e['MOCK_SLEEP']='20'
        pid_file=Path(t.name)/'worker.pid'
        e['MOCK_PID_FILE']=str(pid_file)
        proc=subprocess.Popen(['bash',str(s),'--experiments-dir',str(r),'--jobs','1'],
                              text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=e)
        end=time.monotonic()+5
        while not pid_file.exists() and time.monotonic()<end:
            time.sleep(.05)
        assert pid_file.exists(), 'Mock worker did not start'
        worker_pid=int(pid_file.read_text().strip())
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=6)
        assert proc.returncode == 143, proc.returncode
        time.sleep(.15)
        state=subprocess.run(['ps','-o','stat=','-p',str(worker_pid)],capture_output=True,text=True)
        # A zombie may briefly remain while PID1 reaps it; no RUNNING worker.
        assert state.returncode != 0 or state.stdout.strip().startswith('Z'),state.stdout


def test_low_vram_gates():
    t,s,r,e=fixture()
    with t:
        add(r,'case1')
        e['FAKE_GPU_FREE_MB']='4100'
        res=cmd(s,r,e,'--jobs','auto')
        assert 'Max concurrent validators: 1' in res.stdout
        assert 'PASSED=1' in res.stdout
        add(r,'case2')
        e['FAKE_GPU_FREE_MB']='3800'
        res=cmd(s,r,e,ok=False)
        assert res.returncode == 2 and 'No GPU has 4096' in res.stderr


def test_partial_retry():
    t,s,r,e=fixture()
    with t:
        x=add(r,'batch_1/one')
        (x/'evaluation').mkdir(); (x/'evaluation/old.txt').write_text('PRESERVE')
        res=cmd(s,r,e,'--jobs','1',ok=False)
        assert res.returncode == 1 and 'No pending validations' in res.stdout
        assert (x/'evaluation/old.txt').read_text()=='PRESERVE'
        res=cmd(s,r,e,'--retry-partial')
        assert 'PASSED=1' in res.stdout,(res.stdout,res.stderr)
        p=Path((x/'records/.validate_all_recovery_path').read_text().strip())
        assert p.name=='one' and p != x and (p/'bundle/policy.onnx').exists()
        assert (x/'evaluation/old.txt').read_text()=='PRESERVE'
        res=cmd(s,r,e)
        assert 'skipped=1' in res.stdout


def test_overwrite_complete_partial_and_pending_in_place():
    t,s,r,e=fixture()
    with t:
        complete=add(r,'batch/complete with spaces')
        cmd(s,r,e)
        partial=add(r,'batch/partial')
        (partial/'evaluation').mkdir()
        (partial/'evaluation/old.txt').write_text('old partial result')
        pending=add(r,'batch/pending')
        snapshots={path: path.read_bytes() for exp in (complete,partial,pending)
                   for directory in ('train','configs') for path in (exp/directory).iterdir()}
        result=cmd(s,r,e,'--overwrite','--no-plots','--checkpoint','latest','--seed','123')
        assert 'PASSED=3' in result.stdout and 'SKIPPED=0' in result.stdout,result.stdout
        assert not (r/'.validate_all_recovery').exists()
        assert not (partial/'evaluation/old.txt').exists()
        assert not (complete/'analysis').exists()
        for exp in (complete,partial,pending):
            manifest=json.loads((exp/'records/validation_manifest.json').read_text())
            assert manifest['status']=='complete' and manifest['inputs']['seed']==123
            assert not manifest['inputs']['plots']
        assert all(path.read_bytes()==data for path,data in snapshots.items())
        e['FAKE_GPU_FORBIDDEN']='1'
        assert 'skipped=3' in cmd(s,r,e,'--no-plots','--seed','123').stdout


def test_overwrite_dry_run_preserves_all_artifacts_without_gpu():
    t,s,r,e=fixture()
    with t:
        x=add(r,'complete')
        cmd(s,r,e)
        y=add(r,'partial')
        (y/'export').mkdir()
        (y/'export/old.txt').write_text('keep')
        snapshots={path: path.read_bytes() for path in r.rglob('*') if path.is_file()}
        e['FAKE_GPU_FORBIDDEN']='1'
        result=cmd(s,r,e,'--overwrite','--dry-run')
        assert result.stdout.count('[OVERWRITE')==2,result.stdout
        assert 'previous state: COMPLETE' in result.stdout
        assert 'previous state: PARTIAL' in result.stdout
        assert snapshots=={path: path.read_bytes() for path in r.rglob('*') if path.is_file()}


def test_overwrite_recovered_failure_cannot_reuse_old_recovery():
    t,s,r,e=fixture()
    with t:
        x=add(r,'recovered')
        (x/'export').mkdir()
        cmd(s,r,e,'--retry-partial')
        marker=x/'records/.validate_all_recovery_path'
        recovery=Path(marker.read_text().strip())
        old_files={path: path.read_bytes() for path in recovery.rglob('*') if path.is_file()}
        (x/'force_no_manifest').touch()
        result=cmd(s,r,e,'--overwrite',ok=False)
        assert 'OVERWRITE RECOVERED' in result.stdout,result.stdout
        assert result.returncode==1 and 'FAILED=1' in result.stdout,result.stdout
        assert not marker.exists()
        assert not (x/'records/.validate_all_success').exists()
        assert 'PARTIAL' in cmd(s,r,e,'--dry-run').stdout
        assert all(path.read_bytes()==data for path,data in old_files.items())
        (x/'force_no_manifest').unlink()
        assert 'PASSED=1' in cmd(s,r,e,'--overwrite').stdout
        assert 'COMPLETE' in cmd(s,r,e,'--dry-run').stdout


def test_overwrite_respects_source_lock_and_gpu_admission():
    t,s,r,e=fixture()
    with t:
        x=add(r,'locked')
        cmd(s,r,e)
        snapshots={path: path.read_bytes() for path in x.rglob('*') if path.is_file()}
        with (x/'.validate_all.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result=cmd(s,r,e,'--overwrite',ok=False)
        assert result.returncode==1 and 'LOCKED=1' in result.stdout,result.stdout
        assert all(path.read_bytes()==data for path,data in snapshots.items())
        e['FAKE_GPU_FREE_MB']='3800'
        result=cmd(s,r,e,'--overwrite',ok=False)
        assert result.returncode==2 and 'No GPU has 4096' in result.stderr
        assert all(path.read_bytes()==data for path,data in snapshots.items())


def test_fail_continue_and_failfast():
    t,s,r,e=fixture()
    with t:
        x=add(r,'a'); (x/'force_fail').write_text('true')
        y=add(r,'b')
        res=cmd(s,r,e,'--jobs','1',ok=False)
        assert res.returncode==1 and 'FAILED=1' in res.stdout and 'PASSED=1' in res.stdout,(res.stdout,res.stderr)
        assert (y/'bundle/policy.onnx').exists()

    t,s,r,e=fixture()
    with t:
        x=add(r,'a'); (x/'force_fail').write_text('true')
        y=add(r,'b')
        res=cmd(s,r,e,'--jobs','1','--fail-fast',ok=False)
        assert res.returncode==1 and 'NOT_STARTED=1' in res.stdout,(res.stdout,res.stderr)
        assert not (y/'bundle/policy.onnx').exists()


def test_invalid_cli():
    t,s,r,e=fixture()
    with t:
        add(r,'a')
        res=cmd(s,r,e,'--jobs','0',ok=False)
        assert res.returncode==2
        res=cmd(s,r,e,'--jobs','auto','--gpus','0,0',ok=False)
        assert res.returncode==2
        res=cmd(s,r,e,'--slot-mb','1024',ok=False)
        assert res.returncode==2
        res=cmd(s,r,e,'--checkpoint','unknown',ok=False)
        assert res.returncode==2
        res=cmd(s,r,e,'--checkpoint',ok=False)
        assert res.returncode==2
        res=cmd(s,r,e,'--overwrite','--retry-partial',ok=False)
        assert res.returncode==2 and 'Cannot combine' in res.stderr


def test_selected_checkpoint_required_without_latest_fallback():
    t,s,r,e=fixture()
    with t:
        x=add(r,'best only',valid=False)
        (x/'train/checkpoint_best.pt').write_text('best')
        e['FAKE_GPU_FORBIDDEN']='1'
        res=cmd(s,r,e,'--checkpoint','best','--dry-run')
        assert 'PENDING' in res.stdout and 'checkpoint_best.pt' in res.stdout,res.stdout
        assert not (r/'.validate_all_runs').exists()
        assert cmd(s,r,e,'--dry-run',ok=False).returncode==2
        (x/'train/checkpoint_latest.pt').write_text('latest')
        (x/'train/checkpoint_best.pt').unlink()
        (x/'train/checkpoint_best.pt').symlink_to('missing.pt')
        res=cmd(s,r,e,'--checkpoint','best','--dry-run',ok=False)
        assert res.returncode==2 and 'checkpoint_best.pt' in res.stderr,res.stderr


def test_best_selection_recovery_and_reuse_track_selected_model():
    t,s,r,e=fixture()
    with t:
        x=add(r,'batch/action with spaces')
        best=x/'train/checkpoint_best_100.pt'; best.write_text('best model')
        (x/'train/checkpoint_best.pt').symlink_to(best.name)
        cmd(s,r,e)
        assert 'COMPLETE' in cmd(s,r,e,'--dry-run').stdout
        assert 'PARTIAL' in cmd(s,r,e,'--checkpoint','best','--dry-run').stdout
        res=cmd(s,r,e,'--checkpoint','best','--retry-partial')
        assert 'PASSED=1' in res.stdout,(res.stdout,res.stderr)
        recovery=Path((x/'records/.validate_all_recovery_path').read_text().strip())
        manifest=json.loads((recovery/'records/validation_manifest.json').read_text())
        assert manifest['inputs']['files']['tuned_checkpoint']['path']==str(best.resolve())
        e['FAKE_GPU_FORBIDDEN']='1'
        assert 'skipped=1' in cmd(s,r,e,'--checkpoint','best').stdout
        (x/'train/checkpoint_latest.pt').write_text('new latest model')
        assert 'RECOVERED' in cmd(s,r,e,'--checkpoint','best','--dry-run').stdout
        newer=x/'train/checkpoint_best_200.pt'; newer.write_text('new best model')
        (x/'train/checkpoint_best.pt').unlink()
        (x/'train/checkpoint_best.pt').symlink_to(newer.name)
        assert 'PARTIAL' in cmd(s,r,e,'--checkpoint','best','--dry-run').stdout


def test_last_selection_passes_to_validator_and_manifest():
    t,s,r,e=fixture()
    with t:
        x=add(r,'last')
        last=x/'train/checkpoint_last.pt'; last.write_text('last model')
        res=cmd(s,r,e,'--checkpoint','last')
        assert 'PASSED=1' in res.stdout,(res.stdout,res.stderr)
        manifest=json.loads((x/'records/validation_manifest.json').read_text())
        assert manifest['inputs']['files']['tuned_checkpoint']['path']==str(last.resolve())
        assert 'COMPLETE' in cmd(s,r,e,'--checkpoint','last','--dry-run').stdout
        assert 'PARTIAL' in cmd(s,r,e,'--dry-run').stdout


def test_latest_alias_to_best_reuses_same_validation():
    t,s,r,e=fixture()
    with t:
        x=add(r,'same selected model')
        best=x/'train/checkpoint_best_100.pt'; best.write_text('best model')
        (x/'train/checkpoint_best.pt').symlink_to(best.name)
        (x/'train/checkpoint_latest.pt').unlink()
        (x/'train/checkpoint_latest.pt').symlink_to(best.name)
        cmd(s,r,e)
        e['FAKE_GPU_FORBIDDEN']='1'
        assert 'skipped=1' in cmd(s,r,e,'--checkpoint','best').stdout


def test_changed_model_and_config_cannot_reuse_old_results():
    t,s,r,e=fixture()
    with t:
        x=add(r,'task')
        cmd(s,r,e)
        (x/'train/checkpoint_latest.pt').write_text('new selected model')
        res=cmd(s,r,e,'--dry-run')
        assert 'PARTIAL' in res.stdout and 'COMPLETE' not in res.stdout,res.stdout
        cmd(s,r,e,'--retry-partial')
        recovery=Path((x/'records/.validate_all_recovery_path').read_text().strip())
        assert (recovery/'records/validation_manifest.json').is_file()
        res=cmd(s,r,e,'--dry-run')
        assert 'RECOVERED' in res.stdout,res.stdout
        (x/'configs/evaluation.yaml').write_text('task: changed\n')
        assert 'PARTIAL' in cmd(s,r,e,'--dry-run').stdout


def test_missing_manifest_and_mutated_output_are_rejected():
    t,s,r,e=fixture()
    with t:
        x=add(r,'task')
        (x/'force_no_manifest').touch()
        res=cmd(s,r,e,ok=False)
        assert res.returncode==1 and 'FAILED=1' in res.stdout,(res.stdout,res.stderr)
        assert not (x/'records/.validate_all_success').exists()
    t,s,r,e=fixture()
    with t:
        x=add(r,'task')
        cmd(s,r,e)
        (x/'bundle/policy.onnx').write_text('wrong exported policy')
        assert 'PARTIAL' in cmd(s,r,e,'--dry-run').stdout


def test_seed_and_plot_options_invalidate_reuse():
    t,s,r,e=fixture()
    with t:
        add(r,'task')
        cmd(s,r,e)
        assert 'PARTIAL' in cmd(s,r,e,'--dry-run','--seed','123').stdout
        assert 'PARTIAL' in cmd(s,r,e,'--dry-run','--no-plots').stdout


def test_another_dispatcher_gpu_lease_prevents_overbooking():
    t,s,r,e=fixture()
    with t:
        add(r,'task')
        directory=Path(e['MIMIC_LITE_GPU_LOCK_DIR']); directory.mkdir()
        with (directory/'GPU-000-0.lock').open('w') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
            result=cmd(s,r,e,ok=False)
            assert result.returncode==2 and 'scheduler lease' in result.stdout+result.stderr

if __name__=='__main__':
    tests=[test_dryrun,test_serial_and_skip,test_auto_multi_gpu_and_one_gpu,
           test_two_gpus,test_interrupt_kills_worker_group,test_low_vram_gates,
           test_partial_retry,test_fail_continue_and_failfast,test_invalid_cli,
           test_overwrite_complete_partial_and_pending_in_place,
           test_overwrite_dry_run_preserves_all_artifacts_without_gpu,
           test_overwrite_recovered_failure_cannot_reuse_old_recovery,
           test_overwrite_respects_source_lock_and_gpu_admission,
           test_selected_checkpoint_required_without_latest_fallback,
           test_best_selection_recovery_and_reuse_track_selected_model,
           test_last_selection_passes_to_validator_and_manifest,
           test_latest_alias_to_best_reuses_same_validation,
           test_changed_model_and_config_cannot_reuse_old_results,
           test_missing_manifest_and_mutated_output_are_rejected,
           test_seed_and_plot_options_invalidate_reuse,
           test_another_dispatcher_gpu_lease_prevents_overbooking]
    for fn in tests: run_case(fn.__name__,fn)
    print('ALL TESTS PASS')
