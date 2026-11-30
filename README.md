# uwrlmjlab

基于 mjlab 的机器人强化学习项目，包含速度控制、动作跟踪任务，以及部分机器人的 MuJoCo 仿真播放工具。

## 机器人任务

下表列出项目源码中的任务配置。`Flat` 表示平地，`Rough` 表示复杂地形，`Blind` 表示盲走任务。

| 机器人 | 任务 ID 或任务类型 | 当前 mjlab 1.6 默认导入 |
| --- | --- | --- |
| [Dog27](dog27.md) | `Dog27-Flat-Blind`、`Dog27-Rough-Blind` | 是 |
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

## 目录

- `src/assets/robots/`：机器人模型和参数。
- `src/tasks/`：任务环境、奖励和训练配置。
- `scripts/`：训练、播放和任务列表入口。
- `sim2sim/`：机器人专属仿真播放与转换工具；运行时生成文件放在对应机器人目录的 `generated/` 下。
- `logs/`：训练日志、检查点、导出的模型和相关配置。

W1W 的 HIMLoco 模型转换与播放见 [sim2sim/w1w/README.md](sim2sim/w1w/README.md)。该模型接口与本项目的 mjlab W1W 任务不同。
