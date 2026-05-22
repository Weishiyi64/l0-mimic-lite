# Project Context

## Domain Vocabulary

**Motion tracking** — A reinforcement-learning task where a robot follows a reference motion trajectory. The reference provides target joint states and body kinematics over time.

**Fall recovery** — A standing task variant where some environments start from fallen or unstable initial states and the policy is rewarded for reaching a usable standing posture.

**Tracking stage** — A named training configuration for one phase of the motion-tracking or fall-recovery curriculum. Current L0_V2 stages include Stage I, Stage II, Stage III, and Stage III distillation.

**Motion command** — The command term that loads the reference motion, samples the current reference timestep, exposes target joint/body state, and records tracking metrics.

**Standing motion command** — A motion command variant that also tracks standing/recovery state such as recovery phase, upper-body height, and standing-task sampling.

**Actor observation** — The observation group consumed by the policy actor.

**Teacher actor observation** — The full actor observation group exposed only for Stage III distillation training, where the frozen teacher consumes the larger observation layout.

**Student actor observation** — The reduced actor observation group used by the Stage III student policy after dropping selected terms.

**Task registry** — The `mjlab` registry populated by importing `src.tasks`; scripts use task ids to load environment config, RL config, and runner class.

**Sim2sim check** — A MuJoCo-side policy playback or evaluation script used to verify exported policies and motion/reference handling outside the training environment.

**Motion asset** — A local `.npz`, `.pth`, video, image, or CSV file used as a reference motion, initial state set, or diagnostic artifact.
