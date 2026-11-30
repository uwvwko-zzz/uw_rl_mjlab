# uwrlmjlab

基于 mjlab 的机器人强化学习项目，包含速度控制、动作跟踪任务，以及部分机器人的 MuJoCo 仿真播放工具。

## 机器人任务

下表列出项目源码中的任务配置。`Flat` 表示平地，`Rough` 表示复杂地形，`Blind` 表示盲走任务。

| 机器人 | 任务 ID 或任务类型 | 当前 mjlab 1.6 默认导入 |
| --- | --- | --- |
| [Dog27](dog27.md) | `Dog27-Flat-Blind`、`Dog27-Rough-Blind`、[Dog27-Greeting](#dog27-greeting) | 是 |
| YQZ-000 | `YQZ-000-Flat-Blind`、`YQZ-000-Rough-Blind` | 是 |
| TPOUT | `TPOUT-Flat-Blind`、`TPOUT-Rough-Blind`，以及楼梯、多地形等变体 | 是 |
| W1W | `W1W-Flat-Blind`、`W1W-Rough-Blind` | 否 |
| Go2W | `Unitree-Go2W-Flat-Blind`、`Unitree-Go2W-Rough-Blind` | 否 |
| AllTest6 | 平地、站立行走、精细控制及零指令等变体 | 否 |
| Unitree A2、As2、Go2、G1、G1-23Dof、H1_2、H2、R1 | 各有 `Unitree-<机器人>-Flat` 和 `Unitree-<机器人>-Rough` 速度任务 | 否 |
| Unitree G1、G1-23Dof | 动作跟踪任务，包括无状态估计变体 | 否 |

“否”表示仓库中有任务配置，但当前 [src/tasks/__init__.py](src/tasks/__init__.py) 在 mjlab 1.6 下没有默认导入相应模块，不能仅凭配置存在就认为训练入口已注册该任务。实际可用任务以运行环境中的列表为准；其中也可能包含 mjlab 自带任务。

## 常用入口

在安装好项目依赖的 Python 环境中，从项目根目录运行：

```bash
# 列出当前已注册的任务
python scripts/list_envs.py

# 按关键词筛选
python scripts/list_envs.py --keyword Dog27

# 训练；更多参数使用对应任务的 --help 查看
python scripts/train.py Dog27-Flat-Blind

# 播放训练检查点；更多参数使用对应任务的 --help 查看
python scripts/play.py Dog27-Flat-Blind --checkpoint-file /path/to/model.pt
```

训练与播放依赖 mjlab 和对应的仿真、计算环境；项目的依赖版本见 [setup.py](setup.py)。

## Dog27 Greeting

`Dog27-Greeting` 在平地用 PPO 训练单指令打招呼。每次触发先调整重心（0.35 s），再用另外三轮支撑并抬起右前轮（0.55 s），前后往返挥动两次（1.60 s），最后收腿（0.55 s）并恢复四轮默认站姿。整段约 3.05 s。待机和动作阶段都由策略输出轮腿动作。

| 模块 | 训练设计 |
| --- | --- |
| Actor | 每帧 52 维，共 5 帧、260 维。按机身角速度、重力投影、腿角残差、腿速、轮速、上次策略动作、打招呼状态 `[active, progress]` 拼接各项历史。 |
| Critic | 单帧 75 维。含 Actor 的同类观测，并在腿速后插入机身线速度、四轮腾空时间、接触状态及接触力。 |
| 动作 | 12 个腿位置残差和 4 个轮速目标。腿目标受软限位与 4 rad/s 变化速率约束。 |
| 抬腿与挥手 | 按轮胎底部离地高度惩罚高度误差（−6）和挥手轮触地（−2）。另外三轮同时着地时，按离地高度和机身高度给抬腿奖励（+3），按轮端前后轨迹给挥手奖励（+6）。最终单次前后行程约 6.5 cm。 |
| 平衡与防下蹲 | 约束质心落在三轮支撑区内（−2），并惩罚支撑腿运动、轮子滑移及机身晃动。机身参考高度待机约 47.7 cm、打招呼时约 45.2 cm。低于 42 cm 额外扣分，低于 34 cm 判失败。 |
| 零指令 | 四轮着地加分（+1.5），默认腿角误差扣分（−16），同时约束机身漂移、角速度及轮腿速度。 |

训练回合 18 s。先练 **12 cm** 抬腿和三轮支撑，按默认每轮 24 个策略步计算，从约第 **300** 轮到第 **2200** 轮逐渐提高到 **25 cm**，同时打开挥手轨迹奖励、增大挥幅并收紧支撑稳定约束。日志里可用 `target_lift_height_m` 查看课程目标、`supported_clearance_m` 查看三轮支撑时的抬腿高度、`wave_on_target` 查看符合支撑和高度要求的轨迹命中帧。配置及完整奖励权重见 [greeting_env_cfg.py](src/tasks/velocity/config/dog27/greeting_env_cfg.py)。

在项目根目录训练：

```bash
python -m scripts.train Dog27-Greeting --env.scene.num-envs 4096
```

权重保存到 `logs/rsl_rl/dog27_greeting/`。指定本次训练的 PT 打开 [网页演示](sim2sim/dog27/greeting_gui.py)，点击「打一次招呼」或按 **H** 触发。

```bash
python sim2sim/dog27/greeting_gui.py --checkpoint /path/to/model.pt
```

## 目录

- `src/assets/robots/`：机器人模型和参数。
- `src/tasks/`：任务环境、奖励和训练配置。
- `scripts/`：训练、播放和任务列表入口。
- `sim2sim/`：机器人专属仿真播放与转换工具；运行时生成文件放在对应机器人目录的 `generated/` 下。
- `logs/`：训练日志、检查点、导出的模型和相关配置。

W1W 的 HIMLoco 模型转换与播放见 [sim2sim/w1w/README.md](sim2sim/w1w/README.md)。该模型接口与本项目的 mjlab W1W 任务不同。
