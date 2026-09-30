"""Launch canonical training with runtime PD and transfer-initialization gates."""
import json
import math
from pathlib import Path
import sys

import os
import torch
import torch.distributed as dist
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
import active_adaptation as aa
LIVE_POLICY = None
RUN_DIRECTORY = None

original_init = aa.init


def install_checks(*args, **kwargs):
    result = original_init(*args, **kwargs)
    import torch
    import active_adaptation.helpers as helpers
    from mimic_lite.assets.l0_v2 import L0_V2_CFG, L0_V2_JOINT_NAMES
    import re

    nominal = {}
    for name in L0_V2_JOINT_NAMES:
        matches = [a for a in L0_V2_CFG.actuators.values() if re.fullmatch(a.joint_names_expr, name)]
        assert len(matches) == 1
        a = matches[0]
        ratio = 3.0 if 'ankle' in name else 2.5
        # Kd/Kp removes the gain-armature choice and independently checks zeta.
        assert math.isclose(a.damping / a.stiffness, 2 * ratio / (5 * 2 * math.pi), rel_tol=1e-6)
        nominal[name] = {'kp': float(a.stiffness), 'kd': float(a.damping)}
    original_make = helpers.make_env_policy

    def checked_make(cfg, *make_args, **make_kwargs):
        global LIVE_POLICY, RUN_DIRECTORY
        env, policy = original_make(cfg, *make_args, **make_kwargs)
        LIVE_POLICY = policy
        RUN_DIRECTORY = Path.cwd()
        assert aa.get_world_size() == 2
        from torch.nn.parallel import DistributedDataParallel
        assert isinstance(policy.actor, DistributedDataParallel)
        assert isinstance(policy.critic, DistributedDataParallel)
        source = torch.load(cfg.checkpoint_path, map_location='cpu', weights_only=False)
        current = policy.state_dict()
        for key in ('actor', 'critic', 'vecnorms'):
            assert current[key].keys() == source['policy'][key].keys()
            assert all(torch.equal(v.cpu(), source['policy'][key][k].cpu())
                       for k, v in current[key].items())
        if 'encoder' in source['policy']:
            assert all(torch.equal(v.cpu(), source['policy']['encoder'][k].cpu())
                       for k, v in current['encoder'].items())
        assert cfg.checkpoint_load_mode == 'transfer'
        assert not policy.opt_policy.state and not policy.opt_critic.state
        out = Path.cwd() / f'initialization_rank{aa.get_rank()}.json'
        out.write_text(json.dumps({'status': 'PASS', 'weights_equal': True,
                                   'optimizers_reset': True, 'nominal_pd': nominal,
                                   'world_size': aa.get_world_size(), 'rank': aa.get_rank(),
                                   'device': str(env.device), 'local_environments': env.num_envs}, indent=2))
        # Inspect the first actual reset used for rollout, without adding a reset.
        cmd = env.base_env.command_manager
        refresh = cmd._refresh_future_buffers
        lower = [i for i,n in enumerate(cmd.tracking_joint_names) if any(x in n for x in ('hip','knee','ankle'))]
        assert len(lower) == 12
        audit = {'checks': 0, 'max_reference_delta': 0.0, 'status': 'PASS'}
        previous = None
        previous_ids = None
        def checked_refresh():
            nonlocal previous, previous_ids
            refresh()
            if audit['checks'] >= 100:
                return
            ref = cmd.ref_joint_pos_future_[:, :, lower]
            delta = (ref-ref[:, :1]).abs().max().item()
            assert delta < 1e-5, delta
            now = ref[:, 0].clone()
            if previous is not None:
                same = cmd.motion_ids == previous_ids
                if bool(same.any()):
                    delta = max(delta, (now[same]-previous[same]).abs().max().item())
                    assert delta < 1e-5, delta
            previous, previous_ids = now, cmd.motion_ids.clone()
            audit['checks'] += 1
            audit['upper_random_episodes'], audit['upper_motion_episodes'] = cmd.upper_mode_draws.tolist()
            audit['current_upper_motion_fraction'] = cmd.upper_motion_mask.float().mean().item()
            audit['max_reference_delta'] = max(audit['max_reference_delta'], delta)
            (RUN_DIRECTORY / f'stance_reference_rank{aa.get_rank()}.json').write_text(json.dumps(audit))
        cmd._refresh_future_buffers = checked_refresh
        original_reset = env.reset
        checked = False

        def reset(*reset_args, **reset_kwargs):
            nonlocal checked
            td = original_reset(*reset_args, **reset_kwargs)
            if not checked:
                observed = {}
                for actuator in env.base_env.scene.articulations['robot'].actuators:
                    for i, name in enumerate(actuator.target_names):
                        target = nominal[name]
                        low, high = (.8, 1.2) if any(s in name for s in ('hip', 'knee', 'ankle')) else (.9, 1.1)
                        values = {}
                        for field, default_field, key in (('stiffness', 'default_stiffness', 'kp'),
                                                           ('damping', 'default_damping', 'kd')):
                            default = getattr(actuator, default_field)[:, i]
                            actual = getattr(actuator, field)[:, i]
                            assert torch.allclose(default, torch.full_like(default, target[key]), rtol=1e-5, atol=1e-6)
                            factor = actual / default
                            assert bool(((factor >= low - 1e-5) & (factor <= high + 1e-5)).all())
                            values[key] = {'nominal': target[key], 'actual_min': actual.min().item(),
                                           'actual_max': actual.max().item(), 'factor_std': factor.std().item()}
                        observed[name] = values
                assert set(observed) == set(nominal)
                assert any(v['kd']['factor_std'] > 0 for v in observed.values())
                (Path.cwd() / f'runtime_pd_rank{aa.get_rank()}.json').write_text(json.dumps({'status': 'PASS', 'joints': observed}, indent=2))
                checked = True
            return td

        env.reset = reset
        return env, policy

    helpers.make_env_policy = checked_make
    return result


aa.init = install_checks
sys.path.insert(0, '/workspace/l0_mimic-lite/projects/mimic-lite/scripts')
import train
try:
    train.main()
except SystemExit as exc:
    if exc.code not in (0, None):
        raise
assert LIVE_POLICY is not None
differences = {}
with torch.no_grad():
    for name in ('actor', 'critic'):
        parameters = torch.cat([p.detach().reshape(-1) for p in getattr(LIVE_POLICY, name).parameters()])
        reference = parameters.clone()
        dist.broadcast(reference, src=0)
        delta = (parameters-reference).abs().max()
        dist.all_reduce(delta, op=dist.ReduceOp.MAX)
        differences[name] = delta.item()
        assert delta.item() < 1e-6, (name, delta.item())
(RUN_DIRECTORY / f'ddp_final_rank{aa.get_rank()}.json').write_text(json.dumps(
    {'status': 'PASS', 'world_size': aa.get_world_size(), 'rank': aa.get_rank(),
     'parameter_max_abs_difference': differences, 'updates': LIVE_POLICY.num_updates}, indent=2))
dist.barrier()
dist.destroy_process_group()
