# L0_V2 Training Context

This context names the project-specific concepts used when discussing L0_V2 recovery training, evaluation, and stage changes.

## Language

**Recovery finetune velocity limit**:
A left-right symmetric motor speed limit derived from recovery-policy evaluation peaks by taking the larger observed value within each symmetric joint group and flooring it to an integer rad/s value. It is distinct from the robot's original hardware velocity limit.
_Avoid_: hardware limit, URDF limit, old limit

**Stage III finetune**:
The final L0_V2 training stage after Stage II that keeps mimic/tracking training and adaptive motion sampling active while adding recovery finetune constraints. It is not a recovery-only stage.
_Avoid_: Stage IV, recovery-only finetune

**Training-stage velocity hard constraint**:
The action target speed limit that is active at full strength from L0_V2 Stage I onward during staged training. It uses the recovery finetune velocity limit rather than leaving target rates unrestricted, and it applies to staged training tasks rather than generic L0_V2 tracking or checkpoint tasks.
_Avoid_: soft speed reward, later-stage-only limit

**Stage I relaxed velocity hard constraint**:
The Stage I action target speed limit used when the strict recovery finetune velocity limit prevents the policy from reaching standing. It keeps the hard constraint active from Stage I, but uses 2x the recovery finetune velocity limit only for Stage I. Stage II and Stage III return to the recovery finetune velocity limit.
_Avoid_: removing Stage I hard limit, applying 2x speed to Stage II

## Example Dialogue

Developer: Should Stage III use the hardware velocity limit or the recovery finetune velocity limit?

Domain expert: Use the recovery finetune velocity limit when tuning recovery behavior. Keep left-right symmetric joint groups, choose the larger evaluated peak within each group, then floor it.

Developer: Does Stage III finetune remove mimic/tracking training?

Domain expert: No. Stage III finetune keeps mimic/tracking training active and folds the final recovery constraints into Stage III.

Developer: Should Stage III finetune switch motion sampling to start frames only?

Domain expert: No. Stage III finetune keeps adaptive motion sampling because mimic/tracking training remains active.

Developer: Should Stage III finetune inherit the reference-start-pose alignment from the old Stage IV?

Domain expert: No. Stage III finetune keeps mimic/tracking training active, so reference-start-pose alignment is not part of the Stage III finetune language.

Developer: Should target speed limits wait until Stage II or Stage III?

Domain expert: No. The training-stage velocity hard constraint is active from Stage I onward.

Developer: Should the training-stage velocity hard constraint use a curriculum multiplier?

Domain expert: No. It is active at full strength from the start of Stage I.

Developer: What if Stage I cannot stand up under the recovery finetune velocity limit?

Domain expert: Keep Stage I hard-limited, but relax the Stage I speed table to 2x the recovery finetune velocity limit. Stage II should use the original recovery finetune velocity limit.
