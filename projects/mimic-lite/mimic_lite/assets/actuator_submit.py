"""Opt-in two-batch PD/TN execution, with unchanged MJLab actuator objects.

Only submission is batched. Reset/RNG order, parameter setters, model metadata,
action delay/smoothing and the four physics substeps stay on their original path.
"""
from __future__ import annotations

import atexit
from contextlib import nullcontext
from dataclasses import dataclass, fields
import json
from pathlib import Path
import time

import mujoco
from mjlab.actuator import IdealPdActuator
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import Entity
import torch
import warp as wp

from active_adaptation.assets.asset_cfg import EntityCfg
from active_adaptation.utils.profiling import ScopedTimer
from .tn_actuator import TnGraphData, TnMotorActuator, pd_tn_effort, tn_graph_data


MODES = ("groups", "two_group_serial", "two_group_dual")
PARAMETERS = ("stiffness", "damping", "force_limit", "_tn_torque_scale")


def partition_groups(widths: list[int]) -> tuple[int, int]:
    """A contiguous, balanced cut keeps each original group's parameters a view."""
    if len(widths) < 2 or any(width <= 0 for width in widths):
        raise ValueError("Two-batch execution requires at least two nonempty groups")
    cut = min(range(1, len(widths)),
              key=lambda i: abs(sum(widths[:i]) - sum(widths[i:])))
    return cut, sum(widths[:cut])


def bind_parameters(actuators):
    """Bind live group tensors to contiguous slices, before randomizers are built."""
    widths = [len(act.target_names) for act in actuators]
    packed = {}
    for name in PARAMETERS:
        values = [getattr(act, name) for act in actuators]
        if any(value is None for value in values):
            raise ValueError(f"Uninitialized actuator parameter: {name}")
        packed[name] = torch.cat(values, dim=1)
        offset = 0
        for act, width in zip(actuators, widths):
            setattr(act, name, packed[name][:, offset:offset + width])
            offset += width
    return packed


def batched_effort(qpos, qvel, pos_target, vel_target, effort_target,
                   kp, kd, force_limit, scale, joint_ids, q_ids, v_ids,
                   segments, max_speed):
    """One compiled gather + heterogeneous PD/TN graph; no host state copies."""
    return pd_tn_effort(
        pos_target[:, joint_ids], vel_target[:, joint_ids], effort_target[:, joint_ids],
        qpos[:, q_ids], qvel[:, v_ids], kp, kd, force_limit, scale,
        TnGraphData(segments, max_speed),
    )


@dataclass(kw_only=True)
class ActuatorSubmitEntityCfg(EntityCfg):
    submit_mode: str = "groups"
    submit_timing: bool = False
    submit_cpu_ids: tuple[int, ...] = ()
    submit_check: bool = False

    def build(self):
        return ActuatorSubmitEntity(self)


def configure_entity(asset_cfg, options):
    mode = str(options.get("actuator_submit_mode", "groups"))
    timing = bool(options.get("actuator_timing", False))
    check = bool(options.get("actuator_check_outputs", False))
    cpus = tuple(int(i) for i in options.get("actuator_cpu_ids", ()))
    if mode not in MODES:
        raise ValueError(f"actuator_submit_mode must be one of {MODES}, got {mode}")
    if cpus and (mode != "two_group_dual" or len(cpus) != 2 or cpus[0] == cpus[1]):
        raise ValueError("actuator_cpu_ids requires two distinct CPUs and two_group_dual")
    if check and mode == "groups":
        raise ValueError("actuator_check_outputs is for two-group modes; use "
                         "validate_pd_tn_fusion.py --mode fused for the groups reference")
    if mode == "groups" and not timing and not check:
        return asset_cfg
    if not isinstance(asset_cfg, EntityCfg):
        raise TypeError("Actuator batching requires the repository's MJLab EntityCfg")
    if mode != "groups":
        # Fail on build/load errors before allocating the full simulator or
        # starting baseline evaluation workers. This call launches no GPU work.
        from .native_submit import load_submit_extension
        load_submit_extension()
    values = {field.name: getattr(asset_cfg, field.name) for field in fields(asset_cfg)}
    return ActuatorSubmitEntityCfg(**values, submit_mode=mode, submit_timing=timing,
                                  submit_cpu_ids=cpus, submit_check=check)


class ActuatorSubmitEntity(Entity):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.actuator_executor = None
        if self.cfg.submit_mode != "groups":
            self.actuator_executor = TwoBatchExecutor(self, mj_model, device)
        self._submit_calls = 0

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if self.actuator_executor is not None:
            self.actuator_executor.assert_parameter_storage()

    def _apply_actuator_controls(self):
        timing = self.cfg.submit_timing
        with ScopedTimer("actuator_controls") if timing else nullcontext():
            if self.actuator_executor is not None:
                self.actuator_executor.submit()
                return
            if not timing:
                return super()._apply_actuator_controls()
            # Instrument the unchanged nine-group baseline for attribution.
            self._builtin_group.apply_controls(self._data)
            for act in self._custom_actuators:
                with ScopedTimer("actuator_gather"):
                    command = act.apply_delay(act.get_command(self._data))
                with ScopedTimer("actuator_pd_tn"):
                    effort = act.compute(command)
                with ScopedTimer("actuator_ctrl_write"):
                    self._data.write_ctrl(effort, act.ctrl_ids)
            self._submit_calls += 1

    def close_actuator_executor(self):
        if self.actuator_executor is not None:
            self.actuator_executor.close()


class TwoBatchExecutor:
    def __init__(self, entity, mj_model, device):
        self.entity = entity
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Two-batch PD/TN requires CUDA")
        self.acts = list(entity.actuators)
        if any(type(act) is not TnMotorActuator or
               act.transmission_type != TransmissionType.JOINT or act.has_delay
               for act in self.acts):
            raise ValueError("Two-batch PD/TN requires undelayed TnMotorActuators only; "
                             "the task's action delay is preserved outside these graphs")
        widths = [len(act.target_names) for act in self.acts]
        self.cut, self.split = partition_groups(widths)
        names = [name for act in self.acts for name in act.target_names]
        if len(set(names)) != len(names):
            raise ValueError("Actuator joint groups overlap")
        # Resolve through names, never through policy order or assumed offsets.
        local = {name: i for i, name in enumerate(entity.joint_names)}
        joint_ids = [local[name] for name in names]
        global_joints = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT,
                                        entity.indexing.joints[local[name]].name)
                         for name in names]
        if any(index < 0 for index in global_joints):
            raise ValueError("Could not resolve simulator joints")
        if any(mj_model.jnt_type[index] not in (mujoco.mjtJoint.mjJNT_HINGE,
                                               mujoco.mjtJoint.mjJNT_SLIDE)
               for index in global_joints):
            raise ValueError("Two-batch PD/TN requires scalar joints")
        ctrl_ids = torch.cat([act.global_ctrl_ids for act in self.acts])
        if ctrl_ids.unique().numel() != len(names):
            raise ValueError("Control lanes must be distinct and one per joint")
        self.params = bind_parameters(self.acts)
        self._views = tuple(getattr(act, key) for act in self.acts for key in PARAMETERS)
        self._targets = (entity.data.joint_pos_target, entity.data.joint_vel_target,
                         entity.data.joint_effort_target)
        self._raw = self._raw_arrays()
        self._warp_device = entity.data.data.ctrl.wp_array.device
        self._raw_ptrs = tuple(array.data_ptr() for array in self._raw)
        self.groups = []
        offset = 0
        for start, end in ((0, self.cut), (self.cut, len(self.acts))):
            width = sum(widths[start:end])
            lanes = slice(offset, offset + width)
            tables = [tn_graph_data(act.cfg.tn_table, self.device)
                      for act in self.acts[start:end]]
            if len({table.segments.shape[0] for table in tables}) != 1:
                raise ValueError("Motor tables must use the same padded segment count")
            segments = torch.cat([table.segments[:, None, :].expand(-1, w, -1)
                                  for table, w in zip(tables, widths[start:end])], dim=1)
            maximum = torch.cat([table.max_speed.expand(w)
                                 for table, w in zip(tables, widths[start:end])])
            index = lambda values: torch.tensor(values, dtype=torch.long, device=self.device)
            ids = global_joints[lanes]
            args = (*self._raw[:2], *self._targets,
                    *(self.params[key][:, lanes] for key in PARAMETERS),
                    index(joint_ids[lanes]), index(mj_model.jnt_qposadr[ids]),
                    index(mj_model.jnt_dofadr[ids]), segments, maximum)
            self.groups.append({"args": args, "ctrl_ids": ctrl_ids[lanes],
                                "names": names[lanes],
                                "stream": torch.cuda.Stream(device=self.device)})
            offset += width
        self.native = None
        self.closed = False
        self.calls = self.checked_calls = 0
        self.max_error = 0.0
        self.prepare_seconds = None
        self.output_path = Path.cwd() / "actuator_submit.json"
        atexit.register(self.close)

    def _raw_arrays(self):
        # MJLab's TorchArray.__setitem__ changes streams. Use zero-copy raw views
        # here; the graph's index_copy_ writes ONLY its own disjoint ctrl lanes.
        data = self.entity.data.data
        return tuple(wp.to_torch(getattr(data, key).wp_array)
                     for key in ("qpos", "qvel", "ctrl"))

    @torch.inference_mode()
    def _prepare(self):
        # Compilation/autotuning must not consume the training RNG sequence.
        index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[index]):
            self._prepare_graphs()

    def _prepare_graphs(self):
        from .native_submit import load_submit_extension

        started = time.perf_counter()
        self.assert_parameter_storage()
        extension = load_submit_extension()
        compiled = torch.compile(
            batched_effort, fullgraph=True, dynamic=False,
            options={"emulate_precision_casts": True, "emulate_divison_rounding": True,
                     "triton.cudagraphs": False},
        )
        # Startup-only synchronization. No simulator state/targets/RNG advance.
        torch.cuda.synchronize(self.device)
        for group in self.groups:
            stream = group["stream"]
            with torch.cuda.stream(stream):
                for _ in range(3):
                    output = compiled(*group["args"])
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                # Each concurrent graph has its own memory pool (no pool sharing).
                with torch.cuda.graph(graph, stream=stream):
                    output = compiled(*group["args"])
                    self._raw[2].index_copy_(1, group["ctrl_ids"], output)
                group.update(graph=graph, output=output)
        torch.cuda.synchronize(self.device)
        self.native = extension.Submitter(
            self.device.index if self.device.index is not None else torch.cuda.current_device(),
            [group["graph"].raw_cuda_graph_exec() for group in self.groups],
            [group["stream"].cuda_stream for group in self.groups],
            self.entity.cfg.submit_mode == "two_group_dual",
            self.entity.cfg.submit_timing, list(self.entity.cfg.submit_cpu_ids),
        )
        self.prepare_seconds = time.perf_counter() - started
        print(f"[PD/TN submit] {self.entity.cfg.submit_mode}: "
              f"{[len(g['names']) for g in self.groups]} joints; "
              f"startup {self.prepare_seconds:.2f}s (excluded from steady timing)")

    @torch.inference_mode()
    def submit(self):
        if self.closed:
            raise RuntimeError("PD/TN executor is closed")
        if self.native is None:
            self._prepare()
        # A replaced tensor invalidates capture. Refuse to use stale addresses.
        # Normal resets/set_gains mutate these objects in place.
        if any(getattr(self.entity.data, key) is not value for key, value in zip(
                ("joint_pos_target", "joint_vel_target", "joint_effort_target"), self._targets)):
            raise RuntimeError("PD/TN parameter/target storage replaced; restart with groups mode")
        # Detect Warp data replacement cheaply without creating new tensor views.
        if tuple(getattr(self.entity.data.data, key).data_ptr()
                 for key in ("qpos", "qvel", "ctrl")) != self._raw_ptrs:
            raise RuntimeError("Simulator storage replaced; restart with groups mode")
        timing = self.entity.cfg.submit_timing
        with ScopedTimer("actuator_submit_join") if timing else nullcontext():
            self.native.submit(torch.cuda.current_stream(self.device).cuda_stream,
                               wp.get_stream(self._warp_device).cuda_stream)
        self.calls += 1
        if self.entity.cfg.submit_check:
            self.check_outputs()

    def assert_parameter_storage(self):
        # Resets are a natural lifecycle boundary. Avoid 36 Python attribute
        # checks on every hot-path substep; standard setters mutate in place.
        if any(getattr(act, key) is not view for act, key, view in zip(
            (act for act in self.acts for _ in PARAMETERS),
            PARAMETERS * len(self.acts), self._views)):
            raise RuntimeError("PD/TN parameter storage replaced; restart with groups mode")

    @torch.inference_mode()
    def check_outputs(self):
        """Diagnostic only: compare this very physics step before it advances."""
        torch.cuda.synchronize(self.device)
        for act in self.acts:
            command = act.get_command(self.entity.data)
            act._joint_vel.copy_(command.vel)
            reference = IdealPdActuator.compute(act, command)
            actual = self._raw[2][:, act.global_ctrl_ids]
            torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-5)
            self.max_error = max(self.max_error, (actual - reference).abs().max().item())
        self.checked_calls += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            stats = {}
            if self.native is not None:
                self.native.close()  # Joins worker, then waits for graph streams.
                stats = self.native.stats()
            report = {"mode": self.entity.cfg.submit_mode, "calls": self.calls,
                      "checked_calls": self.checked_calls, "max_abs_error": self.max_error,
                      "group_joints": [group["names"] for group in self.groups],
                      "prepare_seconds": self.prepare_seconds, "native": stats,
                      "check_outputs": self.entity.cfg.submit_check,
                      "timing_enabled": self.entity.cfg.submit_timing,
                      "semantics": "Host intervals overlap across threads; GPU intervals "
                                   "exclude dependency waits. Do not sum host and GPU times."}
            self.output_path.write_text(json.dumps(report, indent=2) + "\n")
        finally:
            atexit.unregister(self.close)
