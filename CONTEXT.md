# L0_V2 Training Context

This context names the project-specific concepts used when discussing L0_V2 recovery training, evaluation, and stage changes.

## Language

**Recovery finetune velocity limit**:
A left-right symmetric motor speed limit derived from recovery-policy evaluation peaks by taking the larger observed value within each symmetric joint group and flooring it to an integer rad/s value. It is distinct from the robot's original hardware velocity limit.
_Avoid_: hardware limit, URDF limit, old limit

**Stage III finetune**:
The final L0_V2 training stage after Stage II that keeps mimic/tracking training and adaptive motion sampling active while adding recovery finetune constraints. It is not a recovery-only stage.
_Avoid_: Stage IV, recovery-only finetune

## Example Dialogue

Developer: Should Stage III use the hardware velocity limit or the recovery finetune velocity limit?

Domain expert: Use the recovery finetune velocity limit when tuning recovery behavior. Keep left-right symmetric joint groups, choose the larger evaluated peak within each group, then floor it.

Developer: Does Stage III finetune remove mimic/tracking training?

Domain expert: No. Stage III finetune keeps mimic/tracking training active and folds the final recovery constraints into Stage III.

Developer: Should Stage III finetune switch motion sampling to start frames only?

Domain expert: No. Stage III finetune keeps adaptive motion sampling because mimic/tracking training remains active.

Developer: Should Stage III finetune inherit the reference-start-pose alignment from the old Stage IV?

Domain expert: No. Stage III finetune keeps mimic/tracking training active, so reference-start-pose alignment is not part of the Stage III finetune language.
