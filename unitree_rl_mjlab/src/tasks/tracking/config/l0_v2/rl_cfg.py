"""RL configuration for L0_V2 tracking and fall recovery tasks."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def l0_v2_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create PPO runner configuration for L0_V2 tracking tasks."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),#隐藏层神经元数量
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,#初始化std
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,#限制一次策略更新幅度
      entropy_coef=0.005,
      num_learning_epochs=5,#同一批数据重复训练5次
      num_mini_batches=4,#每个拆成4个小批次
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,#重视未来奖励
      lam=0.95,#GAE优势估计参数
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="l0_v2_tracking",
    logger="tensorboard",
    save_interval=500,#每间隔500个iteration保存一次checkpoint
    num_steps_per_env=24,#每次PPO更新前，每个并行环境连续采集24个控制步
    max_iterations=30001,
  )
