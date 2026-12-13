# src/tasks 任务清单

按机器人配置目录归并，共 13 组、50 个不同任务 ID。当前 mjlab 1.6.0 环境默认注册 30 个，另有 20 个仅在源码中声明。

统计范围为项目内的注册入口，已展开循环，不含 mjlab 自带任务。默认注册表示导入 [src.tasks](../src/tasks/__init__.py) 后可在注册表中查到，未逐个启动训练。训练和演示配置共用一个 ID。

Dog27 空翻续训阶段见[训练基线](dog27_flip_baselines.md)。

| 机器人配置目录 | velocity | tracking | jump | 合计 | 默认注册 |
|---|---:|---:|---:|---:|---:|
| dog27 | 23 | 0 | 1 | 24 | 24 |
| g1 | 2 | 2 | 0 | 4 | 2 |
| g1_23dof | 2 | 2 | 0 | 4 | 0 |
| a2 | 2 | 0 | 0 | 2 | 0 |
| as2 | 2 | 0 | 0 | 2 | 0 |
| go2 | 2 | 0 | 0 | 2 | 0 |
| go2w | 2 | 0 | 0 | 2 | 0 |
| h1_2 | 2 | 0 | 0 | 2 | 0 |
| h2 | 2 | 0 | 0 | 2 | 0 |
| r1 | 2 | 0 | 0 | 2 | 0 |
| yqz_000 | 2 | 0 | 0 | 2 | 2 |
| all_test6 | 1 | 0 | 0 | 1 | 1 |
| tpout | 1 | 0 | 0 | 1 | 1 |

## dog27

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Dog27-RunJump` | [jump L6](../src/tasks/jump/config/dog27/__init__.py#L6) | 是 | `dog27_standing_jump_distance` |
| `Dog27-AME-Stones-Random` | [velocity L8](../src/tasks/velocity/config/dog27/ame/__init__.py#L8) | 是 | `dog27_ame_stones_random` |
| `Dog27-Backflip-Arc` | [velocity L14](../src/tasks/velocity/config/dog27/backflip/__init__.py#L14) | 是 | `dog27_backflip_arc` |
| `Dog27-Backflip-Arc-Idle` | [velocity L22](../src/tasks/velocity/config/dog27/backflip/__init__.py#L22) | 是 | `dog27_backflip_arc_idle` |
| `Dog27-Biped` | [velocity L7](../src/tasks/velocity/config/dog27/biped/__init__.py#L7) | 是 | `dog27_biped` |
| `Dog27-Flat-Posture` | [velocity L8](../src/tasks/velocity/config/dog27/posture/__init__.py#L8) | 是 | `dog27_flat_posture` |
| `Dog27-Gap-Platform-Student` | [velocity L32](../src/tasks/velocity/config/dog27/gap_platform/__init__.py#L32) | 是 | `dog27_gap_platform_student` |
| `Dog27-Gap-Teacher` | [velocity L16](../src/tasks/velocity/config/dog27/gap_platform/__init__.py#L16) | 是 | `dog27_gap_teacher` |
| `Dog27-Greeting` | [velocity L7](../src/tasks/velocity/config/dog27/greeting/__init__.py#L7) | 是 | `dog27_greeting` |
| `Dog27-High-Wall` | [velocity L7](../src/tasks/velocity/config/dog27/high_wall/__init__.py#L7) | 是 | `dog27_high_wall` |
| `Dog27-Narrow-Velocity` | [velocity L10](../src/tasks/velocity/config/dog27/narrow_velocity/__init__.py#L10) | 是 | `dog27_narrow_velocity` |
| `Dog27-Platform-Blind` | [velocity L8](../src/tasks/velocity/config/dog27/platform_blind/__init__.py#L8) | 是 | `dog27_platform_blind` |
| `Dog27-Platform-Teacher` | [velocity L24](../src/tasks/velocity/config/dog27/gap_platform/__init__.py#L24) | 是 | `dog27_platform_teacher` |
| `Dog27-RC27-Stones-Student` | [velocity L30](../src/tasks/velocity/config/dog27/stones/__init__.py#L30) | 是 | `dog27_rc_stones_student` |
| `Dog27-RC27-Stones-Teacher` | [velocity L22](../src/tasks/velocity/config/dog27/stones/__init__.py#L22) | 是 | `dog27_rc_stones_teacher` |
| `Dog27-Recovery` | [velocity L7](../src/tasks/velocity/config/dog27/recovery/__init__.py#L7) | 是 | `dog27_recovery` |
| `Dog27-Rough-Blind` | [velocity L8](../src/tasks/velocity/config/dog27/locomotion/__init__.py#L8) | 是 | `dog27_blind_velocity` |
| `Dog27-SideFlip` | [velocity L18](../src/tasks/velocity/config/dog27/side_flip/__init__.py#L18) | 是 | `dog27_side_flip_33nm` |
| `Dog27-SideFlip-Aligned` | [velocity L42](../src/tasks/velocity/config/dog27/side_flip/__init__.py#L42) | 是 | `dog27_side_flip_33nm_aligned` |
| `Dog27-SideFlip-DefaultIdle` | [velocity L50](../src/tasks/velocity/config/dog27/side_flip/__init__.py#L50) | 是 | `dog27_side_flip_33nm_default_idle` |
| `Dog27-SideFlip-EarlyHeading` | [velocity L34](../src/tasks/velocity/config/dog27/side_flip/__init__.py#L34) | 是 | `dog27_side_flip_33nm_early_heading` |
| `Dog27-SideFlip-Stable` | [velocity L26](../src/tasks/velocity/config/dog27/side_flip/__init__.py#L26) | 是 | `dog27_side_flip_33nm_stable` |
| `Dog27-SideRoll` | [velocity L7](../src/tasks/velocity/config/dog27/side_roll/__init__.py#L7) | 是 | `dog27_side_roll` |
| `Dog27-Stepping-Stones-Vision` | [velocity L14](../src/tasks/velocity/config/dog27/stones/__init__.py#L14) | 是 | `dog27_stones_vision` |

## g1

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-G1-Tracking` | [tracking L7](../src/tasks/tracking/config/g1/__init__.py#L7) | 否 | — |
| `Unitree-G1-Tracking-No-State-Estimation` | [tracking L15](../src/tasks/tracking/config/g1/__init__.py#L15) | 否 | — |
| `Unitree-G1-Flat` | [velocity L18](../src/tasks/velocity/config/g1/__init__.py#L18) | 是 | `g1_velocity` |
| `Unitree-G1-Rough` | [velocity L10](../src/tasks/velocity/config/g1/__init__.py#L10) | 是 | `g1_velocity` |

## g1_23dof

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-G1-23Dof-Tracking` | [tracking L7](../src/tasks/tracking/config/g1_23dof/__init__.py#L7) | 否 | — |
| `Unitree-G1-23Dof-Tracking-No-State-Estimation` | [tracking L15](../src/tasks/tracking/config/g1_23dof/__init__.py#L15) | 否 | — |
| `Unitree-G1-23Dof-Flat` | [velocity L18](../src/tasks/velocity/config/g1_23dof/__init__.py#L18) | 否 | — |
| `Unitree-G1-23Dof-Rough` | [velocity L10](../src/tasks/velocity/config/g1_23dof/__init__.py#L10) | 否 | — |

## a2

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-A2-Flat` | [velocity L18](../src/tasks/velocity/config/a2/__init__.py#L18) | 否 | — |
| `Unitree-A2-Rough` | [velocity L10](../src/tasks/velocity/config/a2/__init__.py#L10) | 否 | — |

## as2

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-As2-Flat` | [velocity L18](../src/tasks/velocity/config/as2/__init__.py#L18) | 否 | — |
| `Unitree-As2-Rough` | [velocity L10](../src/tasks/velocity/config/as2/__init__.py#L10) | 否 | — |

## go2

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-Go2-Flat` | [velocity L18](../src/tasks/velocity/config/go2/__init__.py#L18) | 否 | — |
| `Unitree-Go2-Rough` | [velocity L10](../src/tasks/velocity/config/go2/__init__.py#L10) | 否 | — |

## go2w

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-Go2W-Flat-Blind` | [velocity L21](../src/tasks/velocity/config/go2w/__init__.py#L21) | 否 | — |
| `Unitree-Go2W-Rough-Blind` | [velocity L13](../src/tasks/velocity/config/go2w/__init__.py#L13) | 否 | — |

## h1_2

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-H1_2-Flat` | [velocity L18](../src/tasks/velocity/config/h1_2/__init__.py#L18) | 否 | — |
| `Unitree-H1_2-Rough` | [velocity L10](../src/tasks/velocity/config/h1_2/__init__.py#L10) | 否 | — |

## h2

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-H2-Flat` | [velocity L18](../src/tasks/velocity/config/h2/__init__.py#L18) | 否 | — |
| `Unitree-H2-Rough` | [velocity L10](../src/tasks/velocity/config/h2/__init__.py#L10) | 否 | — |

## r1

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `Unitree-R1-Flat` | [velocity L18](../src/tasks/velocity/config/r1/__init__.py#L18) | 否 | — |
| `Unitree-R1-Rough` | [velocity L10](../src/tasks/velocity/config/r1/__init__.py#L10) | 否 | — |

## yqz_000

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `YQZ-000-Flat-Blind` | [velocity L21](../src/tasks/velocity/config/yqz_000/__init__.py#L21) | 是 | `yqz_000_blind_velocity` |
| `YQZ-000-Rough-Blind` | [velocity L13](../src/tasks/velocity/config/yqz_000/__init__.py#L13) | 是 | `yqz_000_blind_velocity` |

## all_test6

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `AllTest6-ZeroPostureScaled-Flat` | [velocity L9](../src/tasks/velocity/config/all_test6/__init__.py#L9) | 是 | `all_test6_zero_posture_scaled` |

## tpout

| 任务 ID | 注册位置 | 默认注册 | 实验名 |
|---|---|---|---|
| `TPOUT-Descent-Curriculum-Blind` | [velocity L9](../src/tasks/velocity/config/tpout/__init__.py#L9) | 是 | `tpout_descent_curriculum_velocity` |
