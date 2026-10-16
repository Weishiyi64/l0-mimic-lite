"""Optional graph of the unchanged L0 actuator gather/compute/scatter path."""

import torch
from isaaclab.utils.types import ArticulationActions

from .tn_actuator import L0TnMotorActuator


def install_articulation_cuda_graph(robot):
    """Reduce host submissions without capturing simulation or random sampling.

    Only explicit L0 motors with synchronized delay-ring sizes are supported.
    Parameter and target tensor storage must remain stable; domain randomization
    and partial resets continue writing those tensors in place, as before.
    """
    if getattr(robot, "_l0_articulation_graph_installed", False):
        return
    motors = tuple(robot.actuators.values())
    if not motors or any(type(m) is not L0TnMotorActuator for m in motors):
        raise ValueError("Articulation graph requires only L0TnMotorActuator groups")
    if any(m._tn_graph is not None for m in motors):
        raise ValueError("Disable L0_TN_CUDA_GRAPH before using the articulation graph")
    lengths = {m._command_delay.history_length for m in motors}
    indices = {m._command_delay.write_index for m in motors}
    if len(lengths) != 1 or len(indices) != 1:
        raise ValueError("Articulation graph requires synchronized motor delay rings")
    length, index = lengths.pop(), indices.pop()
    data = robot.data
    q, v = data.joint_pos.clone(), data.joint_vel.clone()
    if not q.is_cuda:
        raise ValueError("Articulation graph requires a CUDA articulation")

    # Warm-up/capture executes eager operations: restore every mutated buffer
    # and Python reference before allowing the first real physics step.
    snapshots = []
    old_outputs = [(m.computed_effort, m.applied_effort) for m in motors]
    for m in motors:
        delay = m._command_delay
        for tensor in (delay.position_history, delay.velocity_history,
                       delay.effort_history, delay.num_pushes, m._joint_vel,
                       m.computed_effort, m.applied_effort):
            snapshots.append((tensor, tensor.clone()))
    for tensor in (robot._joint_effort_target_sim, data.computed_torque,
                   data.applied_torque, data.soft_joint_vel_limits):
        snapshots.append((tensor, tensor.clone()))

    def evaluate(slot):
        outputs = []
        for motor in motors:
            joints = motor.joint_indices
            motor._command_delay.write_index = slot - 1
            action = ArticulationActions(
                joint_positions=data.joint_pos_target[:, joints],
                joint_velocities=data.joint_vel_target[:, joints],
                joint_efforts=data.joint_effort_target[:, joints],
                joint_indices=joints,
            )
            motor._compute_eager(action, q[:, joints], v[:, joints])
            robot._joint_effort_target_sim[:, joints] = action.joint_efforts
            data.computed_torque[:, joints] = motor.computed_effort
            data.applied_torque[:, joints] = motor.applied_effort
            data.soft_joint_vel_limits[:, joints] = motor.velocity_limit
            outputs.append((motor.computed_effort, motor.applied_effort))
        return outputs

    graphs = []
    try:
        stream = torch.cuda.Stream(device=q.device)
        stream.wait_stream(torch.cuda.current_stream(q.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate(0)
        torch.cuda.current_stream(q.device).wait_stream(stream)
        for slot in range(length):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = evaluate(slot)
            graphs.append((graph, outputs))
    finally:
        for tensor, snapshot in snapshots:
            tensor.copy_(snapshot)
        for motor, outputs in zip(motors, old_outputs):
            motor.computed_effort, motor.applied_effort = outputs
            motor._command_delay.write_index = index

    def apply():
        nonlocal index
        q.copy_(data.joint_pos)
        v.copy_(data.joint_vel)
        index = (index + 1) % length
        graph, outputs = graphs[index]
        graph.replay()
        for motor, output in zip(motors, outputs):
            motor._command_delay.write_index = index
            motor.computed_effort, motor.applied_effort = output

    robot._apply_actuator_model = apply
    robot._l0_articulation_graph_installed = True
    print("[L0] Articulation CUDA Graph enabled (unchanged delay/PD/TN operations)", flush=True)
