# TPOUT 轮腿约束

实现位于 `mdp/constraints.py`，由 `env_cfgs.py` 接入多地形课程。
参考 HIMLoco W1W 的轮速、接触、二阶动作平滑、力矩与功率惩罚。

| 奖励项 | 权重 | 计算方式 |
| --- | ---: | --- |
| wheel_velocity_penalty | -0.01 | 停车时所有轮速绝对值之和；运动时离地轮速绝对值之和 |
| wheel_contact_loss | -0.2 | 运动时离地轮数，乘机身直立系数 |
| action_smoothness | -0.005 | 全部动作的 `sum((a[t]-2*a[t-1]+a[t-2])²)` |
| joint_torques | -0.000005 | 全部关节实际执行器力矩平方和 |
| joint_power | -0.000002 | 全部关节 `sum(abs(torque*velocity))`，制动也计入 |

指令三维向量（vx、vy、yaw rate）的范数大于 0.1 时判为运动。停车惩罚不会因为机身已经漂移而解除。
接触判定要求传感器检出接触且接触合力范数大于 1 N；力范数不依赖传感器坐标系。
按轮子名称匹配传感器列，接触过滤使用 `current_contact | previous_contact`，因此连续两帧丢失接触才判为离地。
轮速惩罚、接触缺失惩罚、轮速跟踪和接触奖励使用该过滤；轮速跟踪只计算接地轮，无轮接地时不给跟踪奖励。

每个环境重置时清除自己的接触和动作历史。二阶动作项跳过重置后的前两个采样，避免跨回合差分。
一阶动作变化惩罚沿用现有配置。上述力矩和功率项是软惩罚，不是新增硬限幅；PD、动作尺度和执行器限幅沿用现有设置。


CPU 回归检查：`python -m unittest discover -s tests -v`。

## 当前控制方式：纯 RL 动作

策略直接给出 12 个腿部位置动作和 4 个轮子速度动作，按既定尺度映射给执行器。
不采用动作滤波、额外目标变化速率限制、停车轮速强制归零或外部朝向控制器。
仅保留模型自身的关节机械限位、PD/速度伺服和执行器力矩限幅。

观测完全沿用原来的每帧 55 维、5 帧历史，共 275 维，输出仍为 16 维。
Actor 没有新增朝向误差观测，也没有基于目标朝向的额外奖励或指令修正。
Critic 单独增加 1 维目标朝向误差，输入从 265 维变为 266 维，仅训练使用。
参考朝向在重置时取当前朝向，随后积分请求 yaw rate；零转向指令时保持参考朝向。
sim2sim 使用相同原始指令与直接动作映射；sim2real 的观测维度、顺序和历史布局不变。

## 奖励与探索

停车机身运动惩罚 -5，停车腿速平方均值惩罚 -1，停车原始轮子动作平方惩罚 -0.1，停车实际轮速平方和惩罚 -0.05。
稳定停车时的原始腿部动作变化平方和惩罚 -0.5；该门控只作用于奖励，不影响动作输出。
默认站姿、整体一阶/二阶动作平滑、力矩与功率奖励保留。
独立 yaw rate 跟踪权重 1.5、std=0.35，直接跟踪请求的转向速度。
楼梯横向速度误差平方惩罚 -2；纯前进样本 35%，停车样本 15%。
初始探索标准差 0.3，熵系数 0.002，以减小训练初期不必要的动作波动。


## 多地形上下楼梯课程

唯一训练入口为 `TPOUT-Descent-Curriculum-Blind`，实验目录为 `logs/rsl_rl/tpout_descent_curriculum_velocity/`。
`logs/tpout/descent_curriculum_7500/` 与 `logs/tpout/descent_curriculum_10000/` 的
`model_info.json` 记录了相同的任务和训练运行，两份 ONNX 分别对应第 7500 和 10000 轮。

```bash
python scripts/train.py TPOUT-Descent-Curriculum-Blind --env.scene.num-envs 4096
```

- 台阶高度从 5 cm 到 20 cm，分七档。地形生成器中上行占 35%，下行占 25%。
- `mdp/stairs.py` 计算轮子接触和爬阶完成情况，`mdp/descent_curriculum.py` 根据实际下行落轮情况评定下楼进度。
- `mdp/multiterrain.py` 与 `mdp/lateral_patch.py` 提供多地形指令、横向跟踪和接触奖励。
- `mdp/stability_schedule.py` 根据运动进展逐步调整机身稳定性惩罚。

ONNX 仅用于推理。继续 PPO 训练需要兼容的 PT 存档。
