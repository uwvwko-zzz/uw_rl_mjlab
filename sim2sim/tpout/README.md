# TPOUT GUI sim2sim

TPOUT 已接入本仓库的 `src/assets/robots/tpout`、`src/tasks/velocity/config/tpout` 和 `sim2sim/tpout`。默认使用浏览器 GUI，默认平地。

使用项目内 `.venv-tpout`（mjlab 1.6）运行 TPOUT；原 conda `mjlab`（1.2）继续运行 AllTest6、Go2W 等既有任务。任务注册按 mjlab 版本隔离。统一入口为 `bash scripts/tpout.sh`，会自动选用项目内环境并切换到项目根目录。

```bash
bash scripts/tpout.sh list
bash scripts/tpout.sh test
bash scripts/tpout.sh train TPOUT-Rough-Blind --env.scene.num-envs 4096
```

本次接入保留传入源码的奖励和课程设置；`logs/tpout/params/env.yaml` 是已有模型训练时的配置快照，部分地形参数与当前源码不同。

```bash
bash scripts/tpout.sh play
bash scripts/tpout.sh play --map perlin_rough
bash scripts/tpout.sh play --policy /path/to/policy.onnx --map stairs
bash scripts/tpout.sh play --stand
bash scripts/tpout.sh play --no-gui --headless --duration 5
```

浏览器地址 `http://127.0.0.1:8765`，可通过 `--gui-port` 修改。W/S 前后，A/D 横移，Q/E 转向；面板支持地图切换、重置、推扰、PD/力矩设置、马达强度和延迟。`--no-open-browser` 禁止自动打开浏览器。

模型、默认角度和执行器从 TPOUT 配置自动构建。Actor 每项观测分别堆叠 5 帧，再按项拼接为 275 维；观测关节顺序与动作关节顺序分别解析，轮动作使用原始轴方向符号。策略含归一化，回放不重复归一化。物理步长 0.005 s，策略步长 0.02 s，相位周期 0.6 s。

默认从 `logs/rsl_rl/tpout_blind_velocity/` 和 `logs/tpout/` 寻找最新 ONNX。当前下载模型是 `logs/tpout/policy_10000.onnx`，训练日志和实际训练配置在 `logs/tpout/`。默认发现同时支持 `policy.onnx` 和 `policy_*.onnx`，按修改时间选择；对照实验应显式传入 `--policy`。

输出和地图缓存放在 `sim2sim/tpout/generated/`，不创建 artifacts。GUI 中的预置地图与训练地形生成器不是同一套地形，台阶和斜坡尺寸不自动等于课程上限。

依赖为本地 mjlab 环境以及 mujoco-runtime-control、onnxruntime。不启动训练，也不启动 mjlab GPU 并行环境。

## 全地形挑战地图

```bash
bash scripts/tpout.sh play --map all_terrain
```

也可在 GUI 地图菜单选择“全地形挑战”。从起点沿 +X 前进，依次经过：

| X 范围（m） | 区域 |
|---|---|
| 3～9 | 高 20 cm、深 30 cm 的台阶，上下各 8 级 |
| 11～18 | 25° 上坡和下坡 |
| 20～26 | 15° 横坡，入口出口渐变 |
| 28～35 | 随机崎岖地面，峰谷差约 10 cm |
| 37～43 | 波浪，峰谷差约 20 cm，4 个波形 |
| 45～52 | 交错踏石，顶部高 12 cm，底部低于平地 15 cm |
| 54～59 | 高 15/20 cm 的障碍条 |
| 60～60.4 | 宽 40 cm、深 25 cm 的沟槽 |

整张地图为 68×8 m，区域之间有平地缓冲段。地图用于挑战验证，不修改训练地形；沟槽和踏石不在当前训练配置中。高度场的台阶和沟槽边缘以 5 cm 网格近似，边缘会有插值斜面。

## 本机环境与重建

项目内 `.venv-tpout` 基于原 conda mjlab 环境创建，复用 PyTorch 等大依赖；独立覆盖 mjlab、MuJoCo、Warp、RSL-RL。当前版本为 mjlab 1.6.0、MuJoCo/MuJoCo-Warp 3.11.0、Warp 1.14.0、RSL-RL 5.4.2。

传入说明记录的 RSL-RL 5.5.0 与 PyPI mjlab 1.6.0 的严格依赖冲突，接入环境采用其要求的 5.4.2。Warp 固定 1.14.0，以兼容本机 550 系列驱动。

从已配置的原 conda mjlab 环境重建：

```bash
python -m venv --system-site-packages .venv-tpout
.venv-tpout/bin/python -m pip install -r requirements-tpout.txt
.venv-tpout/bin/python -m pip install --no-deps -e .
bash scripts/tpout.sh test
```

全新环境安装旧任务依赖时使用 `pip install -e '.[legacy]'`；TPOUT 使用 `pip install -e '.[tpout]'`，另安装 `requirements-tpout.txt` 中的回放依赖。两个依赖组合应安装在不同环境中。

原始传入文件和接入前公共脚本已归档到 `backups/tpout_integration_source_20261015.tar.gz`；正式运行不依赖 incoming。

稳定爬阶训练新增 `TPOUT-Stairs-Blind`，训练仅在服务器执行；课程、支撑判据及
保留的力矩/平滑约束见 [训练任务说明](../../src/tasks/velocity/config/tpout/README.md)。
回放新任务导出的 ONNX 时仍使用同一套 275 维观测和 16 维动作映射。

### 台阶与横移联合训练（2026-10-15）

`TPOUT-Balanced-Blind` 保留原台阶任务、出生姿态、动作映射、力矩/功率、
动作平滑和停车约束。地形采样比例为平地 40%、上台阶 40%、下台阶 5%、
其余地形 15%；非台阶运动样本中 60% 为纯横移，左右随机、速度 0.2–0.5 m/s，
每 3–6 秒重新采样。站立样本仍为 15%。台阶指令与逐级晋升条件不变。
额外横向跟踪奖励只在横向指令至少 0.15 m/s 且身体直立时生效；非台阶横移
只减轻单轮离地惩罚，多轮离地不减免。PPO 熵系数从 0.002 调整到 0.01，
初始动作标准差仍为 0.3。日志增加 `Lateral/left_tracking_error`、
`Lateral/right_tracking_error` 和各方向实际速度。训练指标需配合独立横移和
台阶测试判断，不能仅根据轮次确认学会横移。

服务器从零启动（不使用 `--agent.resume True`）：

```bash
PYTHONPATH=. .venv-tpout/bin/python scripts/train.py TPOUT-Balanced-Blind \
  --env.scene.num-envs 4096 --agent.max-iterations 10001 \
  --agent.run-name balanced_from_zero --agent.save-interval 100
```

#### 第二版修正（2026-10-15）

上述初版的熵系数 0.01 已撤回：动作标准差在 100/300/500 轮上升到
0.40/0.60/0.71，随后回合长度塌缩。现在恢复熵系数 0.002，并通过
GaussianDistribution 的 `std_range=(0.05, 0.3)` 限制采样噪声，初始值仍为
0.3；这不裁剪策略均值、不修改力矩或动作映射。横移奖励改为检查整个平面
速度误差，避免同时向前漂移仍拿满额横移奖励。纯横移采样、地形比例、
单轮接触减免和所有终止条件不变。新运行使用 `balanced_v2_from_zero`，
与初版日志分开，启动时显式 `--agent.resume False`。

### 原台阶任务的最小横移补充

`TPOUT-Stairs-Lateral-Blind` 从 `TPOUT-Stairs-Blind` 构造，原地形、接触终止、力矩、动作映射、观测和 PPO 参数保持一致。
原奖励保留，接触惩罚仅对符合下述条件的平地纯横移增加局部减免。唯一的课程改动是：
平地的非停车指令中随机一半改为纯横移，速度 0.15–1.00 m/s，左右各半。
横移样本占比和采样时间不变，仅扩展速度范围。新增跟踪奖励权重为 1.0，
仅在平地、纯横移指令且身体直立时生效。2026-10-16 改为稠密误差改善奖励：
(|目标横速| - |实际横速 - 目标横速|) / max(|目标横速|, 0.3)，
再减去 max(|前后速度| - 0.05, 0) / 0.3 和
max(|转向速度| - 0.1, 0) / 0.5，总值截断到 [-2, 1]。
静止得零增量，大指令下的小幅正确移动也有收益，反向和过冲降低得分。
原有速度奖励继续保留；新增有效样本比例、横移误差、实际横速和前后漂移日志。
不沿用 balanced 的地形占比、接触减免或探索标准差范围。

验证必须同时报告零指令的关节 default 偏差、停车漂移、前进速度误差、
横移时前后漂移及台阶通过情况；回合长度或横向速度单独提高不代表通过。
原 stair 5000 模型的平地零指令 15 秒测试（末 10 秒统计）关节 RMS 偏差
约 0.019 rad，作为姿态回归对照，而非仅凭训练奖励判断。

本次稠密奖励实验使用 4096 环境从零训练，横移采样上限保持 1 m/s。配置隔离测试不能
保证共享策略训练后的其他行为不退化；新模型必须与原阶梯模型进行相同
初始条件的站姿、停车、前进、转向和台阶回归测试后，才可替代原模型。


2026-10-16 起步约束实验（lateral_start_from_zero）：保留 0.15–1 m/s 采样、
原 PPO 和探索参数；增加上述前后 0.05 m/s、转向 0.1 rad/s 容差。
只有平地纯横移、重力 z < -0.95、角速度范数 < 0.5 rad/s、前后速度
< 0.1 m/s、当前至少三轮有力接触且过滤后恰好单轮离地时，接触损失
从 1 减到 0.25（权重 -0.2 不变）。双轮离地、失稳、停车、前进、
转向和楼梯沿用原惩罚。不给抬脚正奖励，不改变硬力矩限制。
这只能证明奖励边界正确；实际横速及站姿、前进、转向、台阶必须复测。


### 多地形指令修正（2026-10-16）
当前任务 TPOUT-Multiterrain-Blind，实验目录 tpout_multiterrain_velocity。
对照 go2w 后撤销平地专属横移设计，旧任务保留用于对照。
所有地形的通用横速范围均为 ±1 m/s；非停车样本中 25% 为纯横移
（幅度 0.15–1 m/s，左右各半）。台阶额外保留 50% 专门前向爬阶，
剩余 25% 为通用指令；其他地形剩余 75% 为通用指令。
通用指令保留前进/转向/混合运动采样，停车比例仍为 15%。
原平面速度奖励本就覆盖所有地形；新增 lateral_tracking 现在也覆盖所有
地形及混合横向指令，前后/转动误差相对于对应指令计算。
单轮抬起减罚不再检查地形名称，仍要求纯横移、直立、三轮有力支撑、
小前后漂移和小角速度。没有给双轮离地或乱抬脚正奖励。
台阶保持整个回合的指令：专门前向爬阶样本用原三阶完成判据；
其他指令用实际沿指令行进距离/请求距离决定地形升级，避免横移被
前向爬阶判据锁住。新增按地形统计横向速度、误差和有效样本数。
硬力矩、站姿、停车、动作映射、地形配比、台阶几何和 PPO 参数未变。
配置测试不能替代多地形模型复测，尤其不能保证台阶横移 1 m/s 已学会。

### 全局机身稳定性修正（2026-10-16）
用户指出平地直行专属门控不能解决全局摇摆问题；rolling_stable_from_zero
已停止，两个 rolling_* 奖励及其门控实现已撤回，不能用于当前任务。
服务器复测确认 3100 轮平地前进俯仰峰峰值约 1.98 度；粗糙地前进也有
摆动，一次粗糙地横移测试摔倒。地形引起的姿态变化不能全部视为无效摆动。
当前修改在所有地形、所有指令下生效：
- 原 body_ang_vel 权重由 -0.1 调到 -1.0，仍为基座世界坐标 X/Y 角速度
  平方和，原函数与参数不变。
- 新增 body_vertical_oscillation，权重 -2.0，惩罚世界垂直速度减去
  时间常数 0.25 秒的一阶低通参考速度后的平方；没有地形或指令门控。
  持续恒速上升/下降没有该项代价，突变与跨阶瞬态仍有代价。
  每个环境独立重置，首样本初始化参考，不把重置当成冲击。
保留多地形横移采样和 ±1 m/s 上限、腿运动惩罚、硬力矩、PPO、
停车、台阶里程碑及地形配置。其他行为仍需实测，不能以配置不变保证。
新实验 body_stable_from_zero，4096 环境从零训练。
所有测试、仿真和模型评估仅在服务器执行。

### 分阶段全局稳定性修正（2026-10-16，当前）
body_stable_from_zero 的横移从训练早期即受抑制；停用其全局垂直速度
波动项，body_ang_vel 恢复已验证多地形基线的 -0.1。
当前新增 stability_refinement（最大额外权重 -0.2），调用同一个
body_angular_velocity_penalty；一个全局系数作用于所有环境，无地形、
方向或接触状态的局部惩罚门控。前 24000 环境步（1000 次 PPO 更新）
系数固定为零。之后对五组实际速度进展分别做 250 步 EMA：
左右纯横移的非台阶组、左右纯横移的台阶组、纯前进组。
进展为 clip(1-|实际速度-目标速度|/|目标速度|,0,1)，失稳样本算零。
每组至少 8 个样本，非台阶左右进展均 >=0.5、台阶左右均 >=0.2、
前进 >=0.7 时，每步系数增加 1/24000。缺样本或退化到 0.4/0.15/0.6
以下时，以五倍速回退；中间区域保持。系数限制在 [0,1]。
因此总角速度权重最多为 -0.3，不改变初期探索参数、硬力矩或腿部代价。
这只是避免早期压制探索的防护，不是成功爬过 20 cm 的证明；
仍需独立评估停车、前进、转向、左右横移及真实越阶。
环境重置不清空全局课程状态；课程状态不保存在当前 PPO checkpoint
中，因此本实验按用户要求从零启动，不用于无说明的中途续训。
新实验 staged_stability_from_zero，服务器 4096 环境。
