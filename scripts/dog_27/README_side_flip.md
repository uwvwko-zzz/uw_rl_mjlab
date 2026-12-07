# Dog27 侧空翻训练

`Dog27-SideFlip` 用 MJLab 和 RSL-RL PPO 在平地训练 Dog27 绕机体前向轴正向旋转一周。策略控制 12 个腿部关节，四个轮子的速度目标固定为零。待机和落地后缩小关节目标的偏移范围，起跳和腾空时开放完整范围。任务保留 Dog27 模型的电机限制。

在仓库根目录使用 MJLab 环境运行。

```bash
python -m scripts.train Dog27-SideFlip --env.scene.num-envs 1024 --agent.max-iterations 3000
```

首次检查启动、采样和保存可使用以下命令。

```bash
python -m scripts.train Dog27-SideFlip --env.scene.num-envs 64 --agent.max-iterations 12 \
  --agent.experiment-name dog27_side_flip_v11_smoke --agent.run-name from_scratch
```

正式训练命令从随机初始化开始，检查点和 TensorBoard 日志位于 `logs/rsl_rl/dog27_side_flip_33nm/` 下。用本次训练的检查点打开浏览器回放，先观察零指令站姿，再按 **H** 或点击「侧空翻一次」。GUI 会继续播放失败后的动作，需要回到初始站姿时使用手动重置。

```bash
python sim2sim/dog27/side_flip_gui.py --checkpoint /path/to/model_2999.pt
```

## 训练和判定

- 站立起步时，约 15% 的 episode 全程保持零指令，15% 在 0.60–2.5 秒之间发出侧空翻指令，其余在 0.25–0.60 秒之间发出指令。待机仍由策略控制，按默认关节角误差、策略动作幅度、机身倾斜和运动量扣分，待机摔倒也会结束 episode。
- 起跳要求此前有轮子支撑，随后所有轮子离地，机身和腿没有触地，并且有向上的速度。左右轮可以先后离地。起跳判定和奖励使用按各刚体质量加权的整机质心竖直速度，奖励同时鼓励向上速度和正向滚转速度，另加一项权重较小的预计腾空转角奖励，最多奖励到一周。超过半圈后的滚转有额外进度奖励；轮子先着地且触地角在 270° 到 450° 之间才给姿态奖励。
- 腾空期间通过重力投影展开带符号的滚转角，保留反转扣分。首次触地冻结转角。站立起步需要至少 0.16 秒腾空，滚转距离一周小于 0.65 弧度且直立轮着地。随后需要四轮支撑、回到站姿并维持低速度至少 0.2 秒。终止、奖励和指标共享同一次物理状态采样。
- 课程初始约 25% 的重置从解析弹道的后段起步，训练落地与恢复。初期混入低下落速度、低滚转速度的临近落地状态。采样范围随后扩展到更早的飞行段，辅助重置比例在 36,000 个策略步内线性降到 15%，默认每轮 24 步，约在第 1,500 轮完成。浏览器回放始终用地面初始状态。
- `standing_attempt`、`standing_launch`、`standing_landing` 和 `standing_success` 是按 episode 记录的标志。混合课程中，以相同一批结束的 episode 的 `standing_success / standing_attempt` 计算站立成功率。单独查看 `assisted_success` 可以判断落地课程的学习进度。结合质心起跳速度 `launch_speed_m_s`、机身根节点起跳速度 `launch_root_speed_m_s`、`launch_roll_rate_rad_s`、`flight_time_s` 和 `landing_turn_rad` 定位卡在起跳还是落地。
- `standing_wheel_first` 记录首次触地时轮子着地且没有非轮部件触地的比例。`idle_pose_error_rad` 和 `idle_tilt_deg` 分别记录待机期间每个 episode 的最大默认关节角 RMS 误差和最大机身倾角。
- 离地时额外奖励整机质心向上速度，并按正向滚转速度加权。只在首次触地前仍在正向滚转时给腾空奖励。`useful_flight_time_s` 记录有效腾空时长，可与总腾空时间和首次触地转角一起检查。
- Actor 保持 255 维。Critic 新增六维 `flight_state`，包括相对平地的机身和质心高度、世界坐标系质心三轴速度以及当前翻转的腾空计时。Critic 总输入为 80 维，旧的 74 维 Critic 检查点无法完整续训。

需要跑纯站立起步的训练对照时，在训练命令末尾加 `--env.commands.side-roll.assisted-fraction 0`。

## 固定物理参数下的轨迹搜索

以下命令在标称 MuJoCo 模型里搜索腿部动作序列。搜索保留训练任务的电机扭矩、扭矩–转速曲线和关节限位。`--checkpoint` 可重复，用现有策略采样的动作作为候选起点。

```bash
python -m scripts.dog_27.search_side_flip --num-envs 256 --iterations 30 \
  --checkpoint /path/to/model.pt --output logs/dog27_side_flip_search/nominal_candidate.npz

python -m scripts.dog_27.search_side_flip \
  --replay logs/dog27_side_flip_search/nominal_candidate.npz
```

脚本保存得分最高的候选，即使它未通过。独立重放统计第一个触地时刻，完整通过要求转角在 360° ±15° 以内、轮子先着地且达到任务的站稳条件。

## 开源参考

- OPT-Mimic 公开了 Solo 8 的轨迹优化代码、强化学习训练代码和动作 CSV，论文里的腾翻演示是 180° 后空翻。这里借鉴了按动作阶段训练的思路，辅助重置使用 Dog27 的站立高度和解析弹道。 [论文](https://arxiv.org/abs/2210.01247) · [训练代码和轨迹](https://github.com/yunifuchioka/opt-mimic-raisim)
- Mini-Cheetah 跳跃规划论文验证了侧向翻转，可作为以后生成 Dog27 动力学参考轨迹的方法来源。本任务目前使用程序生成的初始状态，没有可直接导入的公开 Dog27 侧空翻轨迹。 [四足跳跃规划论文](https://arxiv.org/abs/2207.12002)

## 提高扭矩和限速的仿真任务

侧空翻的髋和小腿仿真扭矩上限为 33 N·m。大腿在标称任务为 60 N·m，在 `Dog27-SideFlip-Boosted` 为 78 N·m。电机空载转速和轮子参数沿用标称模型。标称和 Boosted 侧空翻的腿部目标都不经过变化率限制，仍受关节软限位约束。这组参数用于仿真对照。

```bash
python -m scripts.train Dog27-SideFlip-Boosted --env.scene.num-envs 4096 --agent.max-iterations 1000
python sim2sim/dog27/side_flip_gui.py --boosted --checkpoint /path/to/model.pt
```

训练日志写入 `logs/rsl_rl/dog27_side_flip_v11_boosted/`。轨迹搜索也可加 `--boosted`，新保存的轨迹会记录对应的物理配置，重放时自动读取。

## 标称电机下单独优化蹬地

`search_side_flip_takeoff` 从默认站姿起步，在 MuJoCo 中重复模拟关节控制序列，只保留先有四轮支撑、蹬地阶段无非轮部件触地、随后成功离地的样本。分别搜索质心竖直速度、绕离地时机体前向轴的质心角动量及两者乘积。脚本使用标称电机和关节约束，并重新回放三条最佳候选。

```bash
python -m scripts.dog_27.search_side_flip_takeoff --num-envs 32 --iterations 12 \
  --checkpoint /path/to/model.pt --output logs/dog27_side_flip_search/nominal_takeoff.npz
```

角动量包含各刚体绕自身质心的转动和相对整机质心的平动贡献。搜索结果给出已找到的可达点，用于比较蹬地动作，不能作为硬件的全局极限。

## 固定蹬地，优化收腿和落地

```bash
python -m scripts.dog_27.search_side_flip --device cpu --num-envs 16 --iterations 8 \
  --takeoff logs/dog27_side_flip_search/nominal_takeoff.npz \
  --checkpoint /path/to/model.pt --output logs/dog27_side_flip_search/nominal_flight.npz
python -m scripts.dog_27.search_side_flip --device cpu \
  --replay logs/dog27_side_flip_search/nominal_flight.npz
```

`--takeoff` 固定蹬地搜索中速度与角动量乘积最高的动作序列，重放时从站立开始。检测到离地后才开始执行候选动作，候选可由手工收腿动作或策略生成的空中动作初始化。结果同时保存蹬地和离地后的动作，以及首次触地角度、腾空时间、离地速度、角动量和站稳判定。

## 联合搜索与电机上限对照

```bash
python -m scripts.dog_27.compare_side_flip --device cpu --num-envs 12 --iterations 6 \
  --baseline logs/dog27_side_flip_search/nominal_candidate.npz \
  --output logs/dog27_side_flip_search/joint_comparison
```

两组使用相同随机种子、搜索预算和动作参数化，分别在标称与 Boosted 物理模型中优化左右腿蹬地时间、收腿和展腿。每组保存最优候选及独立重放结果。输出的 `nominal.npz` 和 `boosted.npz` 可直接交给 `search_side_flip --replay`。

V7 给地面起步增加连续的质心向上速度奖励与离地奖励，并在起跳课程中降低直立轮着地的失败惩罚。起跳专用奖励前 6,000 个策略步保持全量，随后到第 24,000 步线性撤除。正式侧空翻成功判定保持原样。

起跳课程将发指令后的前 0.24 秒用于蹲地预加载，奖励保持轮子支撑和跟踪逐步下降的机身高度目标，随后重点奖励质心向上加速。策略始终输出关节控制。`push_crouch_depth_m`、`push_peak_com_vz_m_s` 和 `push_timeout` 用于区分蹲地不足、推蹬不足和离地超时。

V8 在 180–300° 的腾空段奖励非轮碰撞几何体的离地净空与正向滚转；距一周小于 60° 时按机身直立程度、轮子相对非轮部件的高度差及轮子离地高度给接地准备奖励。净空由碰撞几何体包围盒估算，首次触地仍由 MuJoCo 接触传感器判定。

V9 将约 65% 的辅助重置分配给 250–310° 的下降阶段。地面回放无辅助，正式成功率仍按站立起步单独统计。

## V10 联合起跳课程

从随机初始化训练。地面起步最初以质心向上运动和离地为主；第 6,000 到 24,000 个策略步逐步提高正向滚转要求。联合评分对上升速度和滚转速度两项使用调和平均，单项很大、另一项很小只获得少量联合奖励。最终参考值是质心向上 2.0 m/s 和前向轴正向滚转 16 rad/s。`standing_launch_target` 记录两项同时达到参考值的站立起跳，它是诊断指标，独立于完整侧空翻的成功条件。

## Go2 公开侧空翻参考

下载 [Go2 右侧空翻 50 Hz 参考](https://github.com/yusongmin1/go2_flip_TO/blob/main/datasets/go2/mocap_motions_go2/quad_sideflip_right_50hz.txt) 后运行：

```bash
python -m scripts.dog_27.eval_go2_side_flip_reference /path/to/quad_sideflip_right_50hz.txt \
  --output logs/dog27_side_flip_search/go2_reference_tracking.npz
```

脚本按运行时动作关节名称重排，保留 Go2 相对首帧的关节变化，并把首帧对齐 Dog27 默认姿态。动力学回放只发送腿部动作，从实际站姿出发。另用运动学摆姿估算 180° 和 270° 时的非轮部件净空，运动学结果不计作动态成功。

## V11 空中滚转与落地时序

220–300° 的无接触阶段，在保持正向滚转的同时奖励较低的整机前向轴转动惯量。接地准备奖励从 325° 后渐入，完整侧空翻成功判定照旧。对照实验从 V8 `model_499.pt` 初始化，用单进程 4096 个环境微调，按 270–290° 转速、首次触地转角及轮子先着地率验收。

## 待机和朝向回放评估

默认训练使用已验证的 33 N·m 框架及 7 秒回合。使用以下脚本比较检查点的长时间待机、落点和朝向误差。

```bash
python -m scripts.dog_27.eval_side_flip_stability /path/to/baseline.pt /path/to/candidate.pt \
  --num-envs 16 --idle-seconds 25
```

### 从成功检查点微调零指令待机

`Dog27-SideFlip-Idle` 从标称 33 N·m 框架派生。约 6% 的地面重置为纯待机回合，可持续 20 秒；只在待机阶段惩罚单个关节最大的单步动作变化。翻转奖励、原有动作范围、电机限值和观测维度沿用基线。

```bash
python -m scripts.train Dog27-SideFlip-Idle --env.scene.num-envs 4096 \
  --agent.max-iterations 300 \
  --init-checkpoint logs/rsl_rl/dog27_side_flip_33nm/2026-12-07_16-20-20/model_2300.pt
```

日志位于 `logs/rsl_rl/dog27_side_flip_33nm_idle/`。用 `eval_side_flip_stability` 对照 25 秒待机峰值速度、最大动作跳变与地面翻转站稳次数。

### 在待机微调结果上保向与缩小落点偏移

`Dog27-SideFlip-Heading` 沿用待机微调框架，在收到侧空翻指令时记录初始机身朝向与平面位置。推蹬、腾空和恢复阶段按相对起始朝向的误差扣分，合格的首次接地按离起点的距离扣分。空中辅助起步不参与这两项，完整翻转判定照旧。

```bash
python -m scripts.train Dog27-SideFlip-Heading --env.scene.num-envs 4096 \
  --agent.max-iterations 300 \
  --init-checkpoint logs/rsl_rl/dog27_side_flip_33nm_idle/2026-12-07_20-01-25/model_299.pt
```

日志位于 `logs/rsl_rl/dog27_side_flip_33nm_heading/`。用相同的 25 秒待机回放条件，对比站稳时的朝向和位置误差，并检查完整翻转与待机表现是否退化。

### 保向微调时保持零指令待机

`Dog27-SideFlip-Balanced` 从保向版初始化，在待机阶段用冻结的待机版 `model_299.pt` 提供参考动作。PPO 对偏离同一观测下参考动作的输出扣分，保向和落点奖励沿用保向版。继续训练和回放的策略仍是同一个 Actor；参考模型仅在训练中计算待机奖励。

```bash
python -m scripts.train Dog27-SideFlip-Balanced --env.scene.num-envs 4096 \
  --agent.max-iterations 200 \
  --init-checkpoint logs/rsl_rl/dog27_side_flip_33nm_heading/2026-12-07_20-18-14/model_999.pt
```

日志位于 `logs/rsl_rl/dog27_side_flip_33nm_balanced/`。回放验收同时比较 25 秒待机的动作跳变、站稳后的偏航和完整翻转率。
