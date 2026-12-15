# Dog27 速度与动作任务

本目录有 14 个任务组、23 个训练入口。根目录的 [__init__.py](__init__.py) 导入任务组，每组在自己的 `__init__.py` 注册训练配置、回放配置和 Runner。训练命令使用任务 ID，另有独立的[跳跃任务](../../../jump/README.md)，合计 24 个训练入口。详见 [Dog27 任务解析](../../../../../dog27.md)。

| 目录 | 内容 |
|---|---|
| [locomotion](locomotion/) | 全地形盲走、共享平地配置、基础 PPO、地形课程和随机化 |
| [posture](posture/) | 站立与低趴切换 |
| [gap_platform](gap_platform/) | 沟壑教师、高台教师、联合视觉学生 |
| [platform_blind](platform_blind/) | 盲爬高台，独立 PPO 和直线上台奖励 |
| [stones](stones/) | 视觉梅花桩、RC27 教师和学生 |
| [ame](ame/) | AME 随机梅花桩、地图编码器和专用 PPO |
| [high_wall](high_wall/) | 高墙专项训练 |
| [narrow_velocity](narrow_velocity/) | 狭窄地形速度控制 |
| [recovery](recovery/) | 倒地恢复和共享关节动作 |
| [biped](biped/) | 双足站立 |
| [greeting](greeting/) | 打招呼和共享动作指令 |
| [side_roll](side_roll/) | 侧滚翻 |
| [side_flip](side_flip/) | 侧空翻基线和四个续训阶段 |
| [backflip](backflip/) | 后空翻 Arc 与 Arc-Idle 及所需的各层基础配置 |

## 查找训练代码

以 [gap_platform](gap_platform/) 为例，先从 [注册入口](gap_platform/__init__.py) 找到任务 ID，再查看对应配置。

- [gap_env_cfg.py](gap_platform/gap_env_cfg.py) 定义沟壑教师。
- [platform_env_cfg.py](gap_platform/platform_env_cfg.py) 定义高台教师。盲爬高台在 [独立环境配置](platform_blind/env_cfg.py) 中复用高台地形和课程。
- [obstacle_student_env_cfg.py](gap_platform/obstacle_student_env_cfg.py) 定义联合学生环境。
- [obstacle_student_runner.py](gap_platform/obstacle_student_runner.py) 加载两个教师并训练学生。
- [mdp](gap_platform/mdp/) 包含沟壑和高台的地形、奖励及课程逻辑。视觉模型和部分训练逻辑复用 [stones](stones/)。

平地基础函数 [dog27_flat_blind_env_cfg](locomotion/env_cfgs.py) 供其他任务复用，不单独注册。跳跃任务沿用独立的 [jump 目录](../../../jump/config/dog27/)。
