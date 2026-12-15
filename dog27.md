# Dog27 任务设计总览

[**在线演示**](https://uwvwko-zzz.github.io/learn/playground/) · [本地仿真与模型](sim2sim/dog27/README.md) · [导出与评估工具](scripts/dog_27/README.md)

## 任务解析导航

- [共同观测与硬件](#overview)
- [通用特殊地形](#rough)
- [站立与低趴](#posture)
- [平地跳高与跳远](#jump)
- [窄轮距与台阶](#narrow)
- [独立高墙](#wall)
- [视觉梅花桩](#stones)
- [AME 梅花桩](#ame-stones)
- [沟壑 Teacher](#gap)
- [高台 Teacher](#platform-teacher)
- [沟壑与高台视觉 Student](#gap-platform-student)
- [盲爬高台](#platform-blind)
- [倾倒恢复](#recovery)
- [双轮站立与二次训练](#biped)
- [三轮支撑打招呼](#greeting)
- [单指令侧滚](#side-roll)
- [侧空翻](#side-flip)
- [后空翻](#backflip)
- [域随机化](#randomization)
- [训练与断点](#training)
- [历史与辅助任务](#legacy)
- [源码索引](#source)

本文按本地任务配置整理，2026-12-15 补充 AME 随机桩高与两类空翻。历史模型和服务器训练可能使用不同配置。

<a id="overview"></a>

## 共同观测、动作与硬件约定

### 共同的时间、坐标和动作约定

- 物理步长 `0.005s`（200Hz），控制降采样4，策略步长 `0.02s`（50Hz）。
- `vx/vy` 是机身坐标系平面速度，单位m/s；`yaw` 指令实际为偏航角速度，单位rad/s，不是目标世界朝向。
- 基础本体观测不直接给Actor机身线速度、轮地接触、世界位置或高度扫描。这些通常只供Critic或奖励/课程使用。
- 常规移动输出16维，空翻任务见[独立动作约定](#side-flip)。常规输出包括12条腿关节位置残差＋4个轮关节速度动作。上次动作观测是原始策略输出，不是PD扭矩，也不是缩放后的目标值。
- **观测关节顺序**：FR、FL、RR、RL，每腿hip/thigh/calf；轮速观测同为FR、FL、RR、RL。
- **当前mjlab动作顺序**：由执行器匹配后按URDF自然关节顺序解析；腿为FL、FR、RL、RR，每腿hip/thigh/calf，随后轮为FL、FR、RL、RR。
  `preserve_order=True` 不能替代检查实际 `target_names`；部署必须按导出合同映射。上次动作也保持这个动作输出顺序。
- 历史按“每个观测项各自5帧，最旧到最新，再拼各项”排列，不是简单把5个完整帧依次拼接。

### 本体基础观测B（53维）

| 顺序 | 观测 | 维度 | 定义 |
| --- | --- | --- | --- |
| 1 | base_ang_vel | 3 | 机身坐标系角速度 |
| 2 | projected_gravity | 3 | 重力在机身中的单位方向 |
| 3 | command | 3 | [vx,vy,yaw_rate] |
| 4 | joint_pos | 12 | 腿角减对应任务参考角 |
| 5 | joint_vel | 12 | 腿关节速度减默认速度（默认0） |
| 6 | wheel_joint_vel | 4 | 四轮角速度减默认速度（默认0） |
| 7 | actions | 16 | 上次原始策略动作 |

- B=53维；无相位任务5帧为265维。
- 姿态任务保留周期相位 `[sin,cos]` 2维，并加姿态命令2维，得到57×5=285维。
- 跳跃任务没有相位，B后增加高度、距离各1维，得到55×5=275维。
- 老版普通地形275维使用的是B＋相位，不是跳跃命令。**相同输入维度不代表语义相同**。
- 同为265维，普通站姿模型与窄轮距模型的参考角、腿动作尺度仍不同；不能仅靠shape选控制参数。

### Critic 的共同拼接顺序

以下用 **C₀** 表示无扫描、无相位的单帧 Critic（76 维）。箭头按实际拼接顺序排列，括号为维度。

`base_ang_vel(3) → projected_gravity(3) → command(3) → joint_pos(12) → joint_vel(12) → base_lin_vel(3) → foot_air_time(4) → foot_contact(4) → foot_contact_forces(12) → wheel_joint_vel(4) → actions(16)`

- `base_lin_vel` 是机身线速度，`foot_air_time` 是四轮腾空时间，`foot_contact` 是四轮接触状态，`foot_contact_forces` 为四轮各三轴接触力。
- **Cₜ** 表示在 C₀ 的 `joint_vel` 与 `base_lin_vel` 之间插入 `height_scan(187)`，合计 **263 维**。普通地形扫描覆盖 1.6 × 1.0 m，间隔 0.1 m，共 17 × 11 点，按扫描最大距离 5 m 缩放。
- 本文的 `B + 某项` 和 `Cₜ + 某项` 表示按列出的顺序拼接，括号内注明插入位置时以指定位置为准。Actor 的五帧历史按项堆叠，Critic 使用单帧。

### 共同硬件模型与参考姿势

机器人源文件：[URDF](src/assets/robots/dog27/urdf/dog27_3.0.urdf)、[机器人参数](src/assets/robots/dog27/dog27_constants.py)。
腿标称Kp/Kd=80/2；轮是速度控制，标称阻尼增益2。轮速动作按左右镜像关节轴使用±30，速度目标裁剪至约±42.935rad/s。
大腿RS03峰值60Nm、速度约20.944rad/s；髋/小腿/轮RS02峰值17Nm、速度约42.935rad/s，使用DC电机扭矩—转速包络。
这些是控制器/执行器参数，不应和URDF被动关节阻尼或摩擦混为一谈。
小腿硬限位绝对值0～2.5rad；普通软限位因子0.9，姿态和跳跃为0.98。各关节正负限位随左右镜像不同。

正常站姿参考，按FR/FL/RR/RL，每腿[hip,thigh,calf]：

```text
FR [0,  0.6, -1.2]    FL [0, -0.6,  1.2]
RR [0, -0.6,  1.2]    RL [0,  0.6, -1.2]
```

| 任务 | 腿动作尺度 | 位置参考 | 特殊处理 |
| --- | --- | --- | --- |
| 地形/高墙/梅花桩 | 0.35 | 正常站姿 | 普通位置残差 |
| 站立低趴 | 0.35 | 站立和低趴插值 | 先缩放残差，再裁剪到±0.6rad，加插值参考后限制软限位 |
| 跳跃 | 0.6 | 正常站姿 | 软角限位裁剪；零指令/起跳地面阶段有轮刹车逻辑 |
| 窄轮距 | 髋0.08，其余0.35 | 内收站姿 | 完整轮胎包络达到40cm终止 |

### 奖励数值的读法

奖励管理器按 `r_step = dt × Σ(weight × kernel)` 计算，当前dt=0.02s。
下面表格列的是**最终权重**，不是把权重数字直接当成每回合实际收益。
一般持续奖励和跳跃事件奖励仍会乘dt；高墙、梅花桩的一次性奖励函数特意返回 `pulse/dt`，所以分别实际支付每墙+1、每桩+0.25、出口+2。
例如跳跃成功权重+200，对单步事件的实际贡献是+4，不是每次+200。

Huber(x)=0.5x²（abs(x)≤1），否则abs(x)−0.5。不同任务中“平方和”和“平方均值”不能互换。

<a id="rough"></a>

## 通用特殊地形：Dog27-Rough-Blind

### 观测构造

- **Actor（265 维）**：共同本体观测 B，各项 5 帧。腿角相对正常站姿，无周期相位。
- **Critic（263 维）**：Cₜ，包含高度扫描、机身线速度和四轮接触信息。
- **Teacher**：独立 PPO，训练中没有教师策略。

配置：[env_cfgs.py](src/tasks/velocity/config/dog27/locomotion/env_cfgs.py)。Actor=B×5=265，Critic=263；已去掉相位。

### 地形与速度命令

| 地形 | 最终比例 | 参数/用途 |
| --- | --- | --- |
| flat | 18% | 平地 |
| random_rough | 18% | 噪声范围配置1～5cm，噪声离散步长1cm |
| hf_pyramid_slope | 9% | 坡度范围配置0～0.25 |
| wave_terrain | 4.5% | 振幅范围配置0～6cm，2个波 |
| pyramid_stairs | 9% | 顶部出生，主要下楼 |
| pyramid_stairs_inv | 31.5% | 底部出生，主要上楼 |
| high_wall | 10% | 3道80cm宽、8cm厚的墙，间距1.8m |
| hf_pyramid_slope_inv | 0% | 不采样 |

普通混合地形难度0～0.65；10行课程，初始等级最高2。楼梯踏面30cm，高度按级由2.5cm线性升到20cm：`h=0.025+0.175×level/9`。
楼梯配置的step_height_range上界约0.29423m，是为配合difficulty上限0.65，**实际课程最高台阶仍是20cm**。
粗糙/坡道/波浪的配置参数范围不应直接等同于每一级生成的实际幅值，需结合生成器与difficulty解释。

普通环境：命令每3～8s重采样，5%站立采样；非高墙环境按通用随机vx/vy/yaw采样。
高墙环境被专用命令覆盖为前进0.25～0.55m/s，vy=yaw=0，三墙全过后置零。
原先stair_lane/stair_lane20已从当前地形配置移除，相关通道对齐/停滞/登顶奖励也不启用。

速度范围课程仍保留（它与地形课程是两件事）：

| 训练步common_step_counter | 约对应PPO轮数（24步/轮） | vx | vy | yaw_rate |
| --- | --- | --- | --- | --- |
| 0 | 0 | −0.3～0.8 | −0.2～0.2 | −0.8～0.8 |
| 2500×24 | 2500 | −0.5～1.0 | −0.4～0.4 | −0.9～0.9 |
| 6000×24 | 6000 | −0.8～1.5 | −0.6～0.6 | −1～1 |

### 最终奖励表

| 奖励键 | 最终权重 | 含义／生效条件 |
| --- | --- | --- |
| `track_linear_velocity` | +1 | 机身XY速度跟踪：exp(−‖vxy−cxy‖²/σ²)。普通任务σ=0.5，窄轮距σ=0.25。 |
| `track_angular_velocity` | +1 | exp(−[(ωz−cz)²+0.05(ωx²+ωy²)]/σ²)。普通σ=√0.5，窄轮距σ=0.35。 |
| `body_orientation_l2` | -2.5 | 重力投影XY分量平方和，抑制机身倾斜，不约束世界偏航角。 |
| `pose` | +0.5 | 根据站立/行走/奔跑状态切换容许偏差的参考关节姿势奖励；参见 variable_posture。 |
| `body_ang_vel` | -0.1 | 机身横滚/俯仰角速度平方和；不直接惩罚偏航转动。 |
| `is_terminated` | -200 | 失败终止惩罚；超时不计。 |
| `joint_acc_l2` | -2.5e-07 | 腿关节加速度平方和。 |
| `joint_pos_limits` | -10 | 超出软关节角限位的幅度。 |
| `action_rate_l2` | -0.05 | 相邻两次原始策略动作差的平方和。 |
| `stand_still` | -1 | 近零速度指令时，腿角相对默认参考角的平方和；本身不约束轮速或机身漂移。 |
| `wheel_roll_tracking` | +0.35 | 根据vx、yaw、轮半径和轮距生成轮速参考，exp(−平均轮速误差²/8²)；横移时逐渐衰减。 |
| `wheel_contact_bonus` | +0.05 | 四轮触地比例；这是小接触奖励，不是越障成功奖励。 |
| `leg_motion_penalty` | -0.01 | 运动指令下腿关节速度平方均值；倾斜或缺少支撑时减轻，最低为原强度20%。 |
| `commanded_uphill_progress` | +3 | 只对倒金字塔楼梯，在命令向外时奖励实际世界Z爬升速度，裁剪到[−1,1]；不是任意世界X速度奖励。 |
| `wall_completion` | +1 | 每道墙每回合一次；核返回完成脉冲/dt，故权重+1即每墙实际+1，最多三道。 |

当前没有新增 `yaw_rate_error` 项：此前试加的额外角速度误差惩罚已随基线恢复移除。
普通任务 `stand_still` 只约束腿角，**不等于**姿态/窄轮距任务的完整零指令轮速与漂移惩罚。

### 当前地形课程v2

源码：[performance_curriculum.py](src/tasks/velocity/config/dog27/locomotion/mdp/performance_curriculum.py)。
不再用“回合结束净位移超过5m”，也不再用最后一条命令估算整回合路程。

**平地、坡道、波浪：** 换指令后留0.5s缓冲，累计至少5s有效数据。
同时满足vx误差≤0.2m/s、vy误差≤0.15m/s、yaw误差≤0.25rad/s且机身直立的时间计合格。
有效时间合格比例≥80%、整回合直立时间≥90%、无失败终止，记成功。
有效数据足够时合格比例<50%、直立不足，或失败终止，记失败；其他保持。
直立以重力竖直分量>0.85判断。

**随机粗糙地面：** 用时间常数0.2s的指数滤波处理有符号vx/vy/yaw误差，换指令时重置滤波。
在有效时段累计其绝对值，按回合平均误差考核，而不是要求三个瞬时误差同时合格80%。
平均误差分别≤0.2/0.15/0.25、直立≥90%、无失败，成功；任一误差>对应门槛1.75倍、直立不足或失败终止，失败；中间保持。

**楼梯：** pyramid_stairs考核下行三级，pyramid_stairs_inv考核上行三级。
上行用四轮最低轮底支撑高度，下行用四轮最高轮底支撑高度，确保四轮全部通过该级。
四轮接触、重力竖直分量>0.7、横向分量绝对值<0.35，变化达到0.8级并保持0.1s才计进展。
只在稳定触地后初始化参考，出生后落地不算下阶；每方向只累计新的高度极值，不能反复上下同一级刷数。
有平移命令且确实遇障时，沿命令方向速度≤0.03m/s且没有0.25级高度进展，才累计连续停滞。
恢复进展清除当前计时；完成对应方向三级且未失败，成功；曾连续停滞6s仍未完成或失败终止，失败；其他未考核/中间表现。

**高墙：** 完成两道且未失败记课程成功；有效观察≥5s、接近过墙面或发生跨墙、仍不足两道，记失败。
未接近墙的回合不因未完成而失败。三道墙的奖励仍各自计算，全三道完成才把命令置零。

以上均两次成功升一级，三次有效失败降一级；相反结果清另一侧计数，中间/未考核不计次数。
最高级保持，不随机回落。地形等级是训练分布，不能当作固定障碍实测通过率。

### 终止、日志与部署

超时20s；翻倒阈值70°；机身触地接触力超过10N为失败。高墙绕行不奖励、不晋级。
`Terrain/<类型>/` 记录平均/最高等级、各级占比、实际升降比例；`Course/<类型>/` 记录成功/失败/未考核与原因。
还记录上/下阶数、最长连续停滞、平滑vx/vy/yaw误差。原因标签可能重叠，不能相加当失败率。
部署：[sim2sim.py](sim2sim/dog27/locomotion/sim2sim.py)、RC27模型槽；普通GUI端口默认8768，已支持占用时选择其他空闲端口。

<a id="posture"></a>

## 站立与低趴：Dog27-Flat-Posture

### 观测构造

- **Actor（285 维）**：B 的 `command` 后插入 `phase[sin, cos]`（2 维），末尾追加 `posture[mode, blend]`（2 维）。每帧 57 维，各项堆叠 5 帧。腿角观测始终相对正常站姿默认角，混合参考角用于构造腿位置目标与奖励。
- **Critic（80 维）**：C₀ 的 `command` 后插入相同相位（2 维），末尾追加 `posture`（2 维）。
- **Teacher**：独立 PPO。

配置：[posture_env_cfg.py](src/tasks/velocity/config/dog27/posture/posture_env_cfg.py)，[姿势合同](src/assets/robots/dog27/posture.py)。
仅平地，目标是正常站姿前后/侧移/转向、低趴前后/转向，低趴禁止侧移。

### 观测、姿势与命令

Actor=B＋相位2＋posture2，共57×5=285维。posture为 `[目标模式, 当前插值比例]`，模式0站立、1低趴。
Critic=80维、单帧、无高度扫描。观测腿角仍减**正常站姿**参考，动作目标才随姿态命令插值。
相位周期0.6s；姿态切换用2s线性插值，没有额外阶段课程。

低趴参考（FR/FL/RR/RL）：

```text
FR [ 0.43,  1.45, -2.45]    FL [-0.43, -1.45,  2.45]
RR [-0.43, -1.45,  2.45]    RL [ 0.43,  1.45, -2.45]
```

正常机身参考高度0.477m，低趴0.18413m；低趴参考完整视觉几何最高点约0.27522m。
限高要求0.290m，奖励目标留到0.280m；并非只压机身质心高度。
腿残差尺度0.35，缩放后的残差先限±0.6rad，再加插值参考并限制到软关节角。
姿态命令每5～9s采样，低趴概率50%；速度每3～6s采样，零指令35%。
站立vx∈[−0.5,0.7]、vy∈[−0.3,0.3]、yaw∈[−0.8,0.8]。
目标低趴或进入低趴过渡后，vy强制0，vx裁到±0.4、yaw裁到±0.6。

### 最终奖励表

| 奖励键 | 最终权重 | 含义／生效条件 |
| --- | --- | --- |
| `track_linear_velocity` | +1 | 机身XY速度跟踪：exp(−‖vxy−cxy‖²/σ²)。普通任务σ=0.5，窄轮距σ=0.25。 |
| `track_angular_velocity` | +1 | exp(−[(ωz−cz)²+0.05(ωx²+ωy²)]/σ²)。普通σ=√0.5，窄轮距σ=0.35。 |
| `body_orientation_l2` | -2.5 | 重力投影XY分量平方和，抑制机身倾斜，不约束世界偏航角。 |
| `body_ang_vel` | -0.1 | 机身横滚/俯仰角速度平方和；不直接惩罚偏航转动。 |
| `is_terminated` | -200 | 失败终止惩罚；超时不计。 |
| `joint_acc_l2` | -2.5e-07 | 腿关节加速度平方和。 |
| `joint_pos_limits` | -10 | 超出软关节角限位的幅度。 |
| `action_rate_l2` | -0.05 | 相邻两次原始策略动作差的平方和。 |
| `wheel_roll_tracking` | +0.35 | 根据vx、yaw、轮半径和轮距生成轮速参考，exp(−平均轮速误差²/8²)；横移时逐渐衰减。 |
| `wheel_contact_bonus` | +0.05 | 四轮触地比例；这是小接触奖励，不是越障成功奖励。 |
| `posture` | +2 | exp(−腿角相对当前插值姿势的平均平方误差/σ²)；侧移σ=0.5，否则0.22。 |
| `posture_height` | +1 | 姿势过渡结束后跟踪对应机身高度，exp(−[(z−z_target)/0.04]²)。 |
| `low_clearance` | -5 | 稳定低趴时，模型完整几何最高点超出28cm的归一化平方惩罚，尺度3cm。 |
| `low_leg_motion` | -0.005 | 稳定低趴时腿速平方均值。 |
| `zero_command_pose` | -1 | 零指令且姿势过渡结束，腿角相对当前姿势参考的平方和。 |
| `zero_command_drift` | -1 | 零指令下机身线/角速度的有界成本；e/(1+e)，速度尺度0.05m/s和0.1rad/s。 |
| `zero_command_leg_motion` | -0.02 | 零指令且姿势稳定时，12腿关节速度平方均值。 |
| `zero_command_wheel_motion` | -0.04 | 零指令且姿势稳定时，4轮速度平方均值。 |

零指令门槛是 `‖command_xy‖+abs(command_yaw)≤0.1`，且目标模式与插值比例相差<0.01。
姿势、机身漂移、腿速、轮速均对站立和低趴生效，并分别输出静止诊断。
已移除额外“零指令动作变化惩罚”和“零指令轮速目标惩罚”；当前−0.02腿速、−0.04轮速不能与其他任务同名惩罚混淆。

### 课程、随机化与部署

没有地形/奖励课程，30s回合内学习双向姿态切换；重置从正常站立开始，不直接传送成低趴。
沿用基本域随机化，但关闭间隔推扰；质心范围减为X/Y±1.5cm、Z±1cm。软限位因子0.98以容纳2.45rad低趴参考。
部署：[posture_sim2sim.py](sim2sim/dog27/posture/posture_sim2sim.py)，RC27用P切换姿态；独立脚本按其提示使用1/2。
PT转ONNX：[export_posture_onnx.py](scripts/dog_27/export/export_posture_onnx.py)。

<a id="jump"></a>

## 平地站立跳高/跳远：Dog27-RunJump

### 观测构造

- **Actor（275 维）**：B → `jump_height_command`（1）→ `jump_distance_command`（1），每帧 55 维、各项 5 帧。高度指令触发跳跃并指定高度，距离指令提供目标跳距。
- **Critic（85 维）**：C₀ → 高度指令（1）→ 距离指令（1）→ `jump_state`（7）。跳跃状态按离地面机身高度（1）、四阶段 one-hot（4）、锁存目标高度（1）、锁存目标距离（1）拼接。
- **Teacher**：独立 PPO。TPin3 用作设计参考。

配置：[env_cfg.py](src/tasks/jump/config/dog27/env_cfg.py)，[状态机](src/assets/robots/dog27/jump.py)，
[命令/课程](src/tasks/jump/mdp/commands.py)，[奖励适配](src/tasks/jump/mdp/rewards.py)。
参考已验证TPin3的跑跳奖励核，使用普通PPO，没有GenHis。当前奖励版本 `standing_distance_balanced_v4_yaw`。

### 观测、控制和命令

Actor=B＋jump_height_command1＋jump_distance_command1=55×5=275维，无相位。
高度输入乘2；距离不缩放。站立高度命令约0.477，不是0；高度脉冲结束会回到站立高度，但状态机仍锁存此次跳跃目标。
Critic=85维；额外jump_state7=[相对地面机身高度1、阶段one-hot4、目标高度1、目标距离1]。

腿Kp/Kd=80/2，腿动作尺度**0.6**，轮速尺度30、轮控制阻尼2，软角限位0.98。
高度是唯一跳跃触发器（门槛0.62m）；距离只是参数，不触发。
目标高度是**相对地面的机身绝对最高高度**，上限1m，不是站立后再上升1m；最大距离1.2m。
请求时锁存机身位置和朝向。距离取请求位置到**首次落地位置**在锁存朝向上的投影，落地后滚动不计。

自动采样每4s一窗口：40%跳跃，其余普通运动；普通运动中25%零指令，约占总窗口15%。
普通运动vx∈[−2,2]、yaw∈[−0.8,0.8]、vy=0；跳跃窗口速度指令为0。
自动跳跃先固定停车准备0.6s，之后一定发出请求，不再要求“起跳前已停稳”的成功硬门槛。
20%跳跃样本为原地竖跳，距离0；其余按课程范围采样距离。

### 状态机与成功定义

`IDLE → REQUEST → FLIGHT → RECOVERY → IDLE`；高度脉冲0.75s，整个尝试超时4s。
轮接触用当前/上一帧去抖，首次离地需初始化后已有有效地面支撑；向上速度>0.1m/s才锁存合格起跳。
首次落地时锁存距离、横移、最高高度与接触稳定性：

- 高度误差≤5cm、前向距离误差≤5cm、横向偏移≤5cm。
- 首次触地时重力XY范数<0.25、横滚俯仰角速度范数<1.5rad/s。
- 固定0.3s缓冲窗口内不再腾空、不发生失败，才最终判成功。
- **没有首次触地竖直速度硬门槛，没有缓冲期必须完全静止的硬门槛，也没有起跳前停稳硬门槛。**
- 起跳阶段以及零用户速度地面阶段启用轮刹车，防助跑/落地后滑行凑距离。
- 普通站立/移动的高度、姿势、线/角速度跟踪奖励在REQUEST/FLIGHT关闭，防止和发力腾空冲突；触地后恢复。

### 最终奖励表（已覆盖TPin3默认值）

| 奖励键 | 最终权重 | 含义／生效条件 |
| --- | --- | --- |
| `termination` | -50 | 跳跃失败终止核，排除超时。 |
| `tracking_lin_vel` | +7 | TPin3式XY速度跟踪，exp(−误差平方和/0.25)；REQUEST/FLIGHT关闭。 |
| `tracking_ang_vel` | +3 | TPin3式yaw速度跟踪，exp(−误差²/0.25)；REQUEST/FLIGHT关闭。 |
| `orientation` | -8 | 重力XY分量平方和。 |
| `dof_acc` | -1e-07 | 关节速度差/dt得到的加速度平方和。 |
| `action_rate` | -0.02 | 原始动作差平方和。 |
| `torques` | -2e-06 | 执行器扭矩平方和。 |
| `base_height` | -8 | 非跳跃站立高度误差平方；REQUEST/FLIGHT关闭。 |
| `collision` | -5 | 被惩罚连杆接触力幅值超过0.1N的接触数。 |
| `stand_still` | -2 | TPin3原站立腿部稳定核；REQUEST/FLIGHT关闭，与其他任务同名但不是同一函数。 |
| `stance_height` | +8 | 站立高度和倾斜的指数奖励；高度分母0.015、倾斜分母0.2；REQUEST/FLIGHT关闭。 |
| `jump_height_progress` | +6 | 起跳高度脉冲或首次腾空期间，相对目标高度的归一化上升进展，裁剪0～1。 |
| `takeoff` | +2 | 首次腾空且跳跃高度命令有效时的持续探索奖励；不是每次任意蹦跳都计。 |
| `task_max_height` | +4 | 首次腾空/首次触地，锁存最高机身高度与目标的指数得分，尺度5cm。 |
| `velocity_progress` | +3 | 非零普通地面运动时，指令与机身XY/yaw实际速度的点积，裁剪[−1,1]。 |
| `wheel_velocity_tracking` | +2 | 普通地面移动时，根据轮半径及左右轮位置生成轮速目标；跳跃任务自己的核。 |
| `jump_flight_velocity` | +6 | 首次腾空的前向速度得分；采用相对目标速度的Huber归一化收益，原地跳不能拿满距离收益。 |
| `jump_flight_stability` | -4 | 首次腾空的倾斜+0.2×横滚俯仰角速度平方成本。 |
| `jump_landing_stability` | -20 | 首次触地的倾斜+0.25×横滚俯仰角速度平方+0.35×竖直速度平方成本。 |
| `post_landing_stability` | -6 | 落地接触状态下的机身稳定成本，包含竖直速度。 |
| `leg_action_excess` | -0.05 | 腿原始动作绝对值超过2.5的平方成本。 |
| `zero_command_wheel_action` | -2 | 零指令地面站立下，4轮原始策略动作平方和。 |
| `zero_command_wheel_velocity` | -0.002 | 窄轮距：零指令下4轮速平方均值。跳跃：零指令地面站立时轮速平方和。 |
| `zero_command_leg_velocity` | -0.01 | 窄轮距：零指令下12腿速平方均值。跳跃：零指令地面站立时腿速平方和。 |
| `zero_command_body_motion` | -1 | 零指令地面站立下，机身线速度与角速度平方和。 |
| `zero_command_default_pose` | -12 | 零指令站稳时，Σ[(q−q0)²+0.05·abs(q−q0)]。 |
| `pre_takeoff_upward_velocity` | +6 | 原TPin3起跳前向上速度成形核；当前权重由20调到6。 |
| `post_landing_flight` | -8 | 首次落地后再次腾空的成本。 |
| `post_landing_vertical_velocity` | -1.5 | 已落地接触时的竖直速度平方成本。 |
| `jump_launch_velocity` | +12 | REQUEST且仍触地时就奖励前向蹬地速度；目标距离>1cm才生效，避免错过发力时窗。 |
| `jump_lateral_velocity` | -2 | 起跳/首次腾空时，锁存朝向横向速度的Huber成本，尺度0.30m/s。 |
| `jump_heading_error` | -4 | 起跳、首次腾空、首次触地时，相对请求朝向的Huber误差，尺度10°；不限制普通Q/E转向。 |
| `jump_yaw_rate` | -1 | 同一跳跃时窗内偏航角速度Huber成本，尺度0.5rad/s。 |
| `jump_predicted_landing` | +6 | 首次腾空按当前位置速度估算弹道落点；前向尺度0.10m、横向0.05m的有界得分。 |
| `jump_first_landing_distance` | +200 | 首次落地距离及横向误差有界得分；两者成功容差均5cm。 |
| `jump_first_landing_distance_error` | -200 | 首次落地Huber距离成本：前向尺度0.10m、横向0.05m；未落地就失败也计缺失距离。 |
| `jump_success` | +200 | 固定缓冲窗口结束后的成功事件，仅一次。 |
| `jump_failure` | -40 | 跳跃失败事件，仅一次。 |
| `jump_ground_travel` | -4 | REQUEST阶段地面位移超过3cm的平方成本，尺度10cm；防助跑/先滑再跳。 |
| `jump_recovery_stop` | -4 | RECOVERY且用户速度为零、已触地时，平面速度平方+0.2×yaw速度平方。 |
| `jump_first_landing_height_error` | -120 | 首次触地时，对锁存实际最高高度误差施加Huber成本，尺度5cm。 |
| `jump_liftoff_vertical_velocity` | +40 | 离地事件：根据离地高度计算所需向上速度并跟踪，尺度0.35m/s。 |
| `takeoff_delay` | -10 | 高度脉冲有效、请求超过0.3s、尚未合格离地且仍有轮触地时惩罚；每步只计一次。 |
| `flight_leg_height_spread` | -2 | 空中四轮中心在机身坐标系的高度极差；超过4cm部分/10cm后平方，允许四腿共同收放。 |

上表事件项仍按管理器乘dt；高度/距离/姿态成本是独立相加，不用一个相乘门槛把其他学习信号全部抹掉。
`jumping` 和 `jump_landing_velocity` 已从最终配置移除，不能再拿TPin3原始权重表替代本表。
首次落地距离误差在提前失败但未落地时也支付缺失距离成本，避免通过不落地逃避成本。
零指令腿原始动作惩罚权重0，未列为生效项；保留的是实际腿角/腿速/轮速与机身运动约束。

### 距离/高度课程

| 级别 | 非竖跳距离范围 | 目标高度范围 |
| --- | --- | --- |
| 0 | 0.05～0.15m | 0.65～0.7m |
| 1 | 0.05～0.25m | 0.65～0.78m |
| 2 | 0.05～0.4m | 0.65～0.78m |
| 3 | 0.05～0.6m | 0.65～0.78m |
| 4 | 0.05～0.8m | 0.65～0.9m |
| 5 | 0.05～1m | 0.65～1m |
| 6 | 0.05～1.2m | 0.65～1m |

距离为0的竖跳样本不受非零下限约束。普通运动范围不会被跳跃课程压缩。
每次考核要求累计至少512个普通回合和512次非零距离跳跃尝试；普通跟踪指标≥65%、跳跃成功≥60%、稳定首次触地≥60%，
连续两个统计窗口达标升一级。当前实现只升级，不自动降级。

### 终止、随机化与部署

相对地面机身高度<0.30m或重力XY范数>0.70为unsafe；机身/髋/大腿致命接触阈值1N，回合超时20s。
腿初始角±0.05rad；初始根速度各轴±0.5；质心X/Y±1.5cm、Z±1cm；增加关节摩擦0～0.04。
保留摩擦、质量惯量、电机强度/Kp/Kd、编码器与0～20ms延迟等随机化；8～12s只在地面施加XY±0.5m/s推扰。
部署：[jump_sim2sim.py](sim2sim/dog27/jump/jump_sim2sim.py)，PT导出：[export_jump_onnx.py](scripts/dog_27/export/export_jump_onnx.py)。
JumpRunner校验独立policy_contract，并保存/恢复全局跳跃课程等级和统计；匹配275维仍不足以加载旧普通模型。

<a id="narrow"></a>

## 窄轮距移动与10cm台阶：Dog27-Narrow-Velocity

### 观测构造

- **Actor（265 维）**：B，各项 5 帧。腿角相对内收站姿参考。
- **Critic（264 维）**：C₀ → `height_scan`（187）→ `wheel_width`（1）。高度扫描位于基础项末尾，最后一项为完整轮胎横向包络宽度。
- **Teacher**：独立 PPO。

配置：[narrow_velocity_env_cfg.py](src/tasks/velocity/config/dog27/narrow_velocity/narrow_velocity_env_cfg.py)，
[详细说明](src/tasks/velocity/config/dog27/narrow_velocity/README_narrow_velocity.md)。
目标是按指令移动且完整轮胎横向包络<40cm，同时能登上10cm宽台阶；不强制沿独木桥指定路线行走。

### 观测、站姿和宽度定义

Actor=B×5=265维，腿角减**内收参考角**；Critic=264维，增加真实轮胎包络宽度1维，仍保留187点高度扫描。
内收参考：FR[−0.12,0.6,−1.2]、FL[0.12,−0.6,1.2]、RR[0.12,−0.6,1.2]、RL[−0.12,0.6,−1.2]。
髋动作尺度0.08，大腿/小腿0.35。默认完整轮胎横向包络约36.76cm。

宽度不是左右轮中心距离：把轮子视为半径97mm、半厚24.5mm的圆柱，按轮轴姿态计算水平机身坐标系横向投影包络。
37cm起软惩罚，达到40cm失败；空中轮也计入。每物理子步锁存违规，但FK派生值存在一个物理步延迟，不能宣称连续时间绝对保证。

### 地形、指令与课程

50%平地＋50%宽台阶；地块12×12m，平台长3m、宽9m。
台阶环境从平台左右两侧随机出生，指令与出生侧独立。没有桥侧边界、桥中心对齐、世界X推进或完成冲刺奖励。

每3～6s采样：30%零指令；30%直行；20%原地转向；20%边走边转。
移动vx正负均衡，幅值0.15～0.8m/s；yaw正负均衡，幅值0.2～1rad/s；vy=0。

仅实际接近过台阶的回合考核。四轮触地到当前台面、直立且宽度合规，锁存登阶成功。
轮底高度容差=min(台高/2,1.5cm)，防止把最低2cm台阶旁的地面当成登顶。
两次成功升一级，三次接近但未登阶失败降一级；课程2→4→6→8→10cm，封顶10cm。play固定10cm。
**登阶只用于课程，没有登阶奖励。** 登上后继续执行速度指令。

### 最终奖励表

| 奖励键 | 最终权重 | 含义／生效条件 |
| --- | --- | --- |
| `track_linear_velocity` | +2 | 机身XY速度跟踪：exp(−‖vxy−cxy‖²/σ²)。普通任务σ=0.5，窄轮距σ=0.25。 |
| `track_angular_velocity` | +1 | exp(−[(ωz−cz)²+0.05(ωx²+ωy²)]/σ²)。普通σ=√0.5，窄轮距σ=0.35。 |
| `body_orientation_l2` | -2.5 | 重力投影XY分量平方和，抑制机身倾斜，不约束世界偏航角。 |
| `pose` | +0.5 | 根据站立/行走/奔跑状态切换容许偏差的参考关节姿势奖励；参见 variable_posture。 |
| `body_ang_vel` | -0.1 | 机身横滚/俯仰角速度平方和；不直接惩罚偏航转动。 |
| `joint_acc_l2` | -2.5e-07 | 腿关节加速度平方和。 |
| `joint_pos_limits` | -10 | 超出软关节角限位的幅度。 |
| `action_rate_l2` | -0.05 | 相邻两次原始策略动作差的平方和。 |
| `stand_still` | -1 | 近零速度指令时，腿角相对默认参考角的平方和；本身不约束轮速或机身漂移。 |
| `wheel_contact_bonus` | +0.05 | 四轮触地比例；这是小接触奖励，不是越障成功奖励。 |
| `leg_motion_penalty` | -0.02 | 运动指令下腿关节速度平方均值；倾斜或缺少支撑时减轻，最低为原强度20%。 |
| `zero_command_leg_velocity` | -0.02 | 窄轮距：零指令下12腿速平方均值。跳跃：零指令地面站立时腿速平方和。 |
| `zero_command_wheel_velocity` | -0.04 | 窄轮距：零指令下4轮速平方均值。跳跃：零指令地面站立时轮速平方和。 |
| `zero_command_drift` | -1 | 零指令下机身线/角速度的有界成本；e/(1+e)，速度尺度0.05m/s和0.1rad/s。 |
| `velocity_error` | -0.5 | Σ Huber((vxy−cxy)/0.25)，前后方向对称。 |
| `yaw_error` | -0.25 | Huber((ωz−cz)/0.35)。 |
| `narrow_width` | -3 | [max(完整轮胎横向包络−0.37,0)/0.03]²。 |
| `task_failure` | -100 | 失败终止，包含宽度违规；超时/地图边界不计。 |

零指令门槛沿用近零命令判断；分别记录所有零指令和切换0.5s后的settled轮速，避免把制动过程当成稳态。
轮速成本单独按4轮均值计算，不被12个腿关节稀释。固定轮距轮速跟踪项已移除，避免和可变内收站姿冲突。

### 终止、随机化和部署

宽度≥40cm、翻倒、机身碰撞为失败；地块相对XY超±5.5m为超时重置，不扣失败项。
保留摩擦、质量/惯量、质心、电机参数/延迟、编码器、观测噪声；关闭推扰。
使用普通[sim2sim.py](sim2sim/dog27/locomotion/sim2sim.py)或RC27加载265维模型，通过元数据识别内收参考和每关节尺度。

<a id="wall"></a>

## 独立高墙：Dog27-High-Wall

### 观测构造

- **Actor（265 维）**：B，各项 5 帧，腿角相对正常站姿。
- **Critic（263 维）**：Cₜ。越墙课程和奖励另行计算墙体与轮子的相对位置，该数据不作为单独观测项。
- **Teacher**：独立 PPO。

配置：[high_wall_env_cfg.py](src/tasks/velocity/config/dog27/high_wall/high_wall_env_cfg.py)，
[通过判定](src/tasks/velocity/config/dog27/locomotion/mdp/stair_lane.py)，[独立课程](src/tasks/velocity/config/dog27/high_wall/mdp/high_wall.py)。
与混合地形分开注册、单独实验目录；创建它不会自动移除混合地形中的10%高墙。

### 几何、观测与命令

80%高墙＋20%平地。每块8×8m；3道墙宽0.8m、厚0.08m，中心间距1.8m，距出生点1.2/3.0/4.8m。
10级高度由5cm线性到30cm，初始0级。Actor=265、Critic=263，正常站姿动作尺度0.35，无新增Actor地形信息。
高墙环境固定前进采样0.25～0.55m/s；平地vx∈[−0.5,0.8]、vy∈[−0.2,0.2]、yaw∈[−0.8,0.8]，30%平地样本为零指令。
20%平地是为保留基本移动/停车训练，不是另一类高墙难度。

### 越墙判定与奖励

逐轮记录从墙前到墙后的正向穿越；对相邻采样位置插值，在墙面检查横向绝对值<0.35m、轮底至少高于墙高−3cm。
任一轮从侧面或墙顶以下越过判定面，该墙本回合无效，之后回中线不能补领。
四轮越过墙后边缘再加轮半径余量、四轮触地、轮底距地面<3.5cm、直立并持续0.1s，才完成。
三道按顺序计分；每道每回合一次+1，全三道完成后命令归零。
这是离散仿真状态判定，不等同于任意时刻无穿透的物理证明。

| 奖励键 | 最终权重 | 含义／生效条件 |
| --- | --- | --- |
| `track_linear_velocity` | +1 | 机身XY速度跟踪：exp(−‖vxy−cxy‖²/σ²)。普通任务σ=0.5，窄轮距σ=0.25。 |
| `track_angular_velocity` | +1 | exp(−[(ωz−cz)²+0.05(ωx²+ωy²)]/σ²)。普通σ=√0.5，窄轮距σ=0.35。 |
| `body_orientation_l2` | -2.5 | 重力投影XY分量平方和，抑制机身倾斜，不约束世界偏航角。 |
| `pose` | +0.5 | 根据站立/行走/奔跑状态切换容许偏差的参考关节姿势奖励；参见 variable_posture。 |
| `body_ang_vel` | -0.1 | 机身横滚/俯仰角速度平方和；不直接惩罚偏航转动。 |
| `is_terminated` | -200 | 失败终止惩罚；超时不计。 |
| `joint_acc_l2` | -2.5e-07 | 腿关节加速度平方和。 |
| `joint_pos_limits` | -10 | 超出软关节角限位的幅度。 |
| `action_rate_l2` | -0.05 | 相邻两次原始策略动作差的平方和。 |
| `stand_still` | -1 | 近零速度指令时，腿角相对默认参考角的平方和；本身不约束轮速或机身漂移。 |
| `wheel_roll_tracking` | +0.35 | 根据vx、yaw、轮半径和轮距生成轮速参考，exp(−平均轮速误差²/8²)；横移时逐渐衰减。 |
| `wheel_contact_bonus` | +0.05 | 四轮触地比例；这是小接触奖励，不是越障成功奖励。 |
| `leg_motion_penalty` | -0.01 | 运动指令下腿关节速度平方均值；倾斜或缺少支撑时减轻，最低为原强度20%。 |
| `wall_completion` | +1 | 每道墙每回合一次；核返回完成脉冲/dt，故权重+1即每墙实际+1，最多三道。 |

### 高度课程、终止和日志

完成至少两道且未失败终止记成功；尝试接近过墙（距墙面25cm、在墙宽附近），有效运行≥5s仍不足两道，记失败。
未接近且未发生其他失败终止的回合，不因未完成而降级。两次成功升一级、三次失败降一级，封顶30cm。
课程成功只要求两道，但奖励仍各墙一次，不能把两墙课程成功率误写成三墙完整通过率。

回合20s；相对出生点X<−0.7、X>6.5或abs(Y)>3.5按超时重置；翻倒/机身碰撞继承基础失败。
域随机化继承粗糙地形完整配置，包括5～6s间隔推扰。play固定30cm，并让几何与通过判定读取同一固定高度，关闭startup/interval随机化。
日志包括 `Terrain/high_wall/mean_level`、各级占比、逐墙累计完成率、`Course/high_wall/success/failure/unassessed_fraction_total`。
完整逐墙比例分母是本次运行的高墙回合数，混合了所有采样高度，**不是单独30cm成功率**。
部署使用普通sim2sim或RC27，输入合同与普通无相位地形一致。

<a id="stones"></a>

## 视觉梅花桩：RC27 Teacher → Student

### 观测构造

| 训练角色 | 输入构造 |
| --- | --- |
| Teacher Actor（539 维） | B 的五帧历史（265）→ 当前帧的梅花桩特权组（274） |
| Teacher Critic（274 维） | Cₜ（263）→ `goal_relative`（3，赛道目标相对向量）→ `course_progress`（6，六桩已踩标记）→ `parkour_goal`（2，机身平面坐标的当前路标） |
| Student Actor | B 的五帧历史（265）和独立深度张量 `[批量, 4, 48, 64]`。深度按从新到旧排列，分别为当前帧、80、160、240 ms 前。 |
| Student Critic | 蒸馏训练没有独立 Critic。环境的 274 维特权组和本体历史一同用于冻结 Teacher 生成动作标签。 |

配置：[stones_env_cfg.py](src/tasks/velocity/config/dog27/stones/stones_env_cfg.py)，
[相机合同](src/assets/robots/dog27/stones_vision.py)，[奖励/课程](src/tasks/velocity/config/dog27/stones/mdp/stones_vision.py)，
[详细说明](src/tasks/velocity/config/dog27/stones/README_stones_vision.md)。
本任务当前按**真实渲染深度相机**实现，不是用高度扫描或桩坐标伪装视觉。

### 当前任务：观测与蒸馏

- **Teacher**：用 PPO 训练，不开深度相机。输入 265 维本体历史（53维×5帧，无周期相位），再拼接 274 维特权观测，共 539 维；PPO Critic 只用 274 维特权观测。特权信息包括 187 点地形高度、机身速度、接触、目标向量、六桩状态及当前二维路标。
- **Student**：在原尺寸赛道上执行自己的动作，冻结的 Teacher 根据同一时刻的状态给出动作标签，Student 用动作误差在线蒸馏；不另做 PPO。输入只有 `obs[1,265]` 和 `depth[1,4,48,64]`，不会读取高度扫描、路标或踩桩状态。CNN 编码深度，和本体特征合并，输出 `actions[1,16]`。训练动作采样标准差固定 0.05，ONNX 使用确定性动作。
- **相机与控制**：相机装在机身前部 [0.24, 0, 0.04] m，向下倾斜 50°，垂直视场 70°，每帧 64×48；无效深度按最远处理，有效深度裁剪至 0.05–3 m 后除以 3；四帧按最新到最旧排列，对应 0/80/160/240 ms，启动时用首帧补齐。MuJoCo 渲染近裁面按场景 extent 换算为实际 2 cm，随后仍按 0.05–3 m 裁剪并归一化。控制周期 20 ms；腿 Kp/Kd=80/2、动作尺度0.35，轮速尺度30、阻尼2。当前仍未完成 D435i 实机匹配。

### 过桩奖励、成功和失败

RC27 Teacher 保留基础姿态、限位、接触、轮速等奖励，用以下路径奖励引导过桩。训练命令仍是前向 0.15–0.35 m/s，横移和转向命令均为 0；中途会朝落脚路标调整身体，这不等同于会跟踪外部转向指令。

| 项 | 权重 | 判定 |
| --- | --- | --- |
| `parkour_goal_velocity` | +1.5 | 速度在当前路标方向上的投影除以前进命令，截到 [-1,1]；完赛后改为跟踪机身前向速度。 |
| `parkour_goal_yaw` | +0.5 | 完赛前奖励朝向当前路标，限制目标朝向的前向分量，避免车身略过路标后要求掉头。 |
| `stone_touch` | 每桩 +0.25 | 按左一→右一→左二→右二→左三→右三推进，由目标同侧前轮领踩；需要轮心投影在当级有效桩面内、轮底接近台顶且轮子有接触。路标只是引导，不代替踩桩判定。 |
| `stones_finish` | 一次 +2 | 六桩全部有效确认后，四轮同时接触出口台面且机身直立，立即锁存成功；不额外等待 0.2 s。 |

起步 0.75 s 宽限后，完赛前踩低地会终止；越界、跌倒和超时也结束回合。接触判定结合高度与平面范围，尚未按具体接触 geom 识别桩顶。完整过桩与单桩奖金均为实际一次性贡献。

### Teacher 的两套课程

1. **台面五级**：所有级别保持原来的侧向位置、20 cm 宽、10 cm 高和远侧边缘，只往来路方向加长。其余五桩长 50 / 42.5 / 35 / 27.5 / 20 cm；左一从 30 cm 逐级缩到 20 cm，避免侵入出发台。前四级依次要求踩到第 2 / 3 / 4 / 5 桩，最终级要求六桩加出口。连续两局达标升一级，连续三局不达标降一级。
2. **辅助起始姿态**：开始约一半回合让左前轮已在左一、另外三轮留在入口台，用 IK 姿态练习难点“迈右一”。左一只预置进度，不补发奖励。原尺寸的辅助回合积累至少 256 局后，按右一成功率 EMA 从 50% 到 80% 将辅助比例从 50% 逐渐降至零，只降不升。正式成功率 `standard_completion` 只统计原尺寸、正常起点；同时看 `rc_terrain_fraction` 和 `assisted_right_one_ema`，以免把辅助回合的进展当作正式完赛。

Student 及正式评估使用标准起点、六桩原始尺寸和固定桩位，无辅助起点和台面扩大。比赛障碍为两排各三桩，单桩 20×20 cm、高 10 cm，两排中心相距 40 cm，同排前后间距 60 cm、两排前后错开 30 cm；入口和出口台各 80×80 cm。

### RC27 比赛 GUI 与模型接管

[RC27 模型映射](sim2sim/dog27/rc_27/config/dog27.yaml)的 `6` 号指向
四帧 Student ONNX（配置路径为 `artifacts/dog27_rc_stones_student_history4/policy.onnx`）。
启动 `python sim2sim/dog27/rc_27/sim2sim.py`，先用 `1` 号地形模型在入口用 W/S 和 Q/E 对准、停稳，
再按 `6`（也可用网页下拉框）。只重新初始化策略历史，保留机器人姿态、位置和速度；视觉策略接管后自动持续收到 `[0.25, 0, 0]`，无需再按 W。GUI 显示策略实际使用的最新深度帧（近亮远暗）。过桩后手动按 `1` 切回地形模型，切换时清空速度指令；现有 GUI 不会根据出口自动换回或自动刹停。

在 RC27 地图上已用实际 ONNX 验证槽位接管、前进指令和网页深度帧输出。正式评价应分别记六桩有效接触及出口完赛；仅看到机身越过桩区不能替代完赛统计。

<a id="ame-stones"></a>

## AME 梅花桩

[环境配置](src/tasks/velocity/config/dog27/ame/env_cfg.py) · [训练参数](src/tasks/velocity/config/dog27/ame/rl_cfg.py) · [模型与 PPO](src/tasks/velocity/config/dog27/ame/model.py) · [随机地形与课程](src/tasks/velocity/config/dog27/ame/mdp/stones_ame.py)

| 任务 ID | 训练和播放地形 |
| --- | --- |
| [现有 RC27 Teacher / Student](#stones) | 独立的 RC27 固定赛道，正式评估使用原尺寸六桩。 |
| `Dog27-AME-Stones-Random` | 一整片随机桩阵。训练有八级，每级四种布局。重置时切换同级布局，播放从八种独立的最高难度布局中切换。 |

每块地形 8×8 m，中央 6×7.5 m 区域布置 180 个方形或矩形桩，入口、出口各有一条 1 m 深的平台。桩长、桩宽和桩心偏移独立采样，前后和左右的间隙均有变化。入门桩长宽 42–48 cm，高 5 cm，第六级长宽 25–39 cm，第七级 22–34 cm，第八级 20–30 cm，后三档平台基准高度均为 15 cm。训练起点沿入口宽度随机分布。连续两次完赛升一级，连续三次失败降一级。

### 随机桩高课程

入口和出口平台保持基准高度，每个桩在基准高度上独立均匀采样偏移。等级从 0 开始，与 GUI 的 `--level` 一致。

| 等级 | 平台高度（cm） | 单桩随机偏移（cm） | 桩面高度范围（cm） |
| --- | ---: | ---: | ---: |
| 0、1、2 | 分别为 5、7、9 | 0 | 各级内等高 |
| 3 | 11 | ±1 | 10～12 |
| 4 | 13 | ±2 | 11～15 |
| 5 | 15 | ±3 | 12～18 |
| 6 | 15 | ±4 | 11～19 |
| 7 | 15 | ±5 | 10～20 |

最高级相邻两桩的理论高度差可达 10 cm。随机偏移描述地形生成范围，模型通过率需在多种布局上单独评估。

### 观测、奖励与演示

策略保留现有五帧本体历史和 16 维腿位置／轮速动作。仿真射线提供 yaw 对齐的 21×33 高程图，间距 5 cm。模型在内部补上 `x/y` 坐标，CNN 得到 187 个局部特征，16 头交叉注意力用机器人状态查询并汇总成 64 维。Actor 和 Critic 分别用同结构编码器。机器人在桩阵中任选路线，奖励沿场地前进的新进度。四轮同时接触对岸出口台、机身直立时算完赛，踩桩间低地或离开场地边界会结束回合。

```bash
PYTHONPATH=. python scripts/train.py Dog27-AME-Stones-Random
PYTHONPATH=. python scripts/play.py Dog27-AME-Stones-Random --checkpoint-file /path/to/model.pt
python sim2sim/dog27/ame/stones_ame_gui.py --checkpoint logs/dog_27/ame/model_5000.pt --level 7
```

[`stones_ame_gui.py`](sim2sim/dog27/ame/stones_ame_gui.py) 是浏览器 PT 演示：W/S 前后、A/D 横移、Q/E 转向，松手归零；面板滑块在八级之间切换，走完或失败后自动重置并打印原因。地形每级保留两种布局，重置时轮换，`--layouts 1` 可减为一种，两者峰值内存都约 2.2 GB。播放配置的每级八种布局（8 行 × 8 列）在 14 GB 内存的本机上会触发 OOM，每级四种布局的峰值也超过 3.5 GB。

AME 训练目录为 `logs/rsl_rl/dog27_ame_stones_random/`。导出的 ONNX 输入为 `obs[1,265]` 和 `height_map[1,1,21,33]`，输出为 `actions[1,16]`。训练和播放使用仿真高程图。

AME 把单 Query 的地形注意力改写为先汇总地形、再投影 Value，并由 PyTorch 的融合注意力执行汇总。沿用原有权重与 checkpoint。支持原生 BF16 的 CUDA 设备默认用混合精度做 PPO 更新，采样和模型导出用 FP32。需要对照时可传 `--agent.algorithm.use-mixed-precision False`。

BF16 更新默认用 `torch.compile` 编译两个 AME 编码器的前向方法。首轮含编译开销，常规测速取热身后的更新时间。需要对照即时执行时可传 `--agent.algorithm.compile-encoder False`。

随机桩阵使用 MuJoCo Warp 的 `nxn` 碰撞候选搜索，训练入口可用 `--env.sim.broadphase sap_segmented` 复测原来的搜索方式。

<a id="gap"></a>

## 独立沟壑：Dog27-Gap-Teacher

### 观测构造

- **Teacher Actor（533 维）**：B 的五帧历史（265）→ 沟壑特权组（268）。
- **Teacher Critic（268 维）**：Cₜ → `gap_edges`（5），依次为近沿机身平面相对位置（2）、远沿机身平面相对位置（2）、沟宽（1）。
- **Teacher 作为蒸馏标签源**时沿用同样的 533 维 Actor，负责沟壑和平地样本。

### 地形、观测与指令

这是单独训练的 PPO Teacher，也为联合视觉 Student 提供动作标签。训练约 80% 沟壑、20% 平地，
沟深暂定 50 cm，沟宽依次为 **10–80 cm，每级 5 cm**，两岸同高。
Actor 用 265 维本体历史加 268 维特权观测；特权包括基础高度扫描和新增的两侧沟沿相对向量及沟宽（5维）。
机器人动作、控制参数和动力学随机化沿用普通地形任务。

速度指令为机身坐标系 `vx [-0.45,0.75]`、`vy [-0.30,0.30]` m/s、`yaw [-0.8,0.8]` rad/s。
训练约 25% 为零指令，其他包括纯前后、纯横移、纯转向、组合指令和偏采样的直行练习。

### 奖励、课程与终止

保留线速度和角速度跟踪；近零指令额外压轮速（-0.04）、腿速（-0.02）和机身漂移（-1），
不在跨沟时覆盖操作者指令。落到对岸且四轮在岸面支撑、机身直立持续三步后，每回合一次 +2。
成功后 0.3 秒轻惩罚竖直速度和横滚/俯仰角速度（权重 -1，两部分分别封顶），不影响前进指令。
掉进沟底终止。课程只评估成功跨沟、确实尝试跨沟未成功或掉沟，原地停和普通移动不会因此扣级；
两次成功升一级，三次失败降一级，80 cm 封顶。

### 训练与演示

本地训练示例为 `PYTHONPATH=. python scripts/train.py Dog27-Gap-Teacher --env.scene.num-envs 4096`。
评估：`PYTHONPATH=. python scripts/play.py Dog27-Gap-Teacher --checkpoint-file /path/to/model.pt --num-envs 1 --viewer viser`。
Teacher 的 play 配置固定 80 cm。键盘 GUI 默认用旧权重测 60 cm，可通过 `--width-cm 80` 测 80 cm，并用 `--checkpoint` 指定对应权重。[任务配置](src/tasks/velocity/config/dog27/gap_platform/gap_env_cfg.py) · [PT 演示 GUI](sim2sim/dog27/gap_platform/gap_teacher_gui.py)

<a id="platform-teacher"></a>

## 独立高台：Dog27-Platform-Teacher

[高台 Teacher 配置](src/tasks/velocity/config/dog27/gap_platform/platform_env_cfg.py) · [联合视觉 Student 与深度蒸馏](#gap-platform-student)

### 观测构造

- **Teacher Actor（531 维）**：B 的五帧历史（265）→ 高台特权组（266）。
- **Teacher Critic（266 维）**：Cₜ（其中射线起点额外抬高 0.90 m）→ `platform_edge`（3），依次为台沿在机身平面坐标系中的两个分量（2）和台高（1）。
- **Teacher 作为蒸馏标签源**时沿用同样的 531 维 Actor，负责高台样本。

### 地形、指令与观测

单个垂直台沿接高平台，无斜坡或中间台阶。沿用沟壑 Teacher 的手动速度采样、基础动力学随机化与控制参数；训练约 60% 台下起步登台、25% 台上起步下台、15% 平地。
上下台分别统计课程，高度 **10–100 cm，每级 5 cm**。Actor 本体历史 265 维加特权 266 维；特权在基础高度扫描上新增台沿相对方向和台面高度，共 3 维。高台专用扫描将 187 条向下射线的起点抬高 0.90 m，只扫地形组；高程仍以 base_link 为参考，间距、量程和归一化不变。Teacher 无相机，也为联合视觉 Student 提供高台动作标签。

### 登台奖励与课程

收到朝向平台的移动指令、距台沿约 18 cm 内且至少一只后轮撑着低地时，机身和前轮共同抬升的新进度累计最多 +0.4（20 cm 及以下关闭，20–50 cm 线性启用）、两前轮首次获得台面支撑 +0.6；随后后轮抬高的新进度累计最多 +0.5、两后轮首次获得台面支撑 +0.75；四轮各自确认台面接触后，全部留在台沿内侧、未掉下台面且机身直立 0.10 秒 +2；允许短暂抬轮，不再用竖直速度作成功门槛。用轮子接触、位置和轮底高度联合判断台面支撑。机身碰撞按原有规则处理。两次登台成功升级、三次有效失败降级；不尝试登台的回合不影响课程。

### 下台奖励、课程与基础运动

下台从台上距边约 1 m 的位置面向低地起步，仍要给移动指令。约 40% 的专门下台回合先停 0.8–1.4 秒再直走。前轮越沿和下探的新进度累计最多 +0.45，按四轮落到低地的新进度累计最多 +0.60。四轮在低地支撑且机身直立持续 0.10 秒给 +2；下台成功前已有轮子落地时，软罚过大的竖直速度、横滚和俯仰角速度。
下台两次成功升一级、三次有效失败降一级，和上台各自统计。障碍地形约 85% 的回合持续给 0.35–0.65 m/s 前进指令直到回合结束；只有这些专门回合参与升降级。其余障碍回合和全部平地回合练手动接管，继续采样零指令、纯转向和纯横移，两方向都采样。零指令的轮腿目标由策略输出，不覆盖轮速目标。零指令静止采用通用地形基础奖励。纯转向额外惩罚转速误差和前后/横向漂移；纯横移额外惩罚横速误差、前后漂移和偏航。

### 训练与演示

键盘 GUI 用 `--descent --height-cm 100` 测台上起步，用 `--height-cm 100` 测上台；用 `--checkpoint` 指定要评估的权重。[任务配置](src/tasks/velocity/config/dog27/gap_platform/platform_env_cfg.py) · [PT 演示 GUI](sim2sim/dog27/gap_platform/platform_teacher_gui.py)

训练：`PYTHONPATH=. python scripts/train.py Dog27-Platform-Teacher --env.scene.num-envs 4096`。从已验证的 80 cm Teacher 权重续训时可设置 `DOG27_PLATFORM_WARM_CURRICULUM=1`，上台从 60/70/80 cm 混合起步，下台仍从 10 cm 起步；从零训练不要设置此变量。

<a id="gap-platform-student"></a>

## 沟壑与高台联合视觉 Student · Dog27-Gap-Platform-Student

### 观测构造

| 训练角色 | 输入构造 |
| --- | --- |
| Student Actor | B 的五帧历史（265）与独立深度张量 `[批量, 4, 48, 64]`，深度为当前帧、80、160、240 ms 前。 |
| Student Critic | 蒸馏训练没有独立 Critic。 |
| 冻结的沟壑 Teacher Actor（533 维） | B 的五帧历史（265）→ `gap_teacher`（268，即 Cₜ 使用普通扫描并追加 `gap_edges(5)`）。 |
| 冻结的高台 Teacher Actor（531 维） | B 的五帧历史（265）→ `platform_teacher`（266，即 Cₜ 使用抬高扫描并追加 `platform_edge(3)`）。 |
| 标签路由 | `route(1)` 按地形选择教师，平台为 1，沟壑和平地为 0。仅训练端路由器读取这个字段。 |

任务 `Dog27-Gap-Platform-Student` 用一个 CNN 策略在线蒸馏两份冻结 Teacher。

### 地形与课程

环境约 40% 固定 80 cm 沟壑、40% 高台（10–100 cm，5 cm 一档）、20% 平地。训练启动时抽样全部台高。

### 观测、标签与训练目标

沟壑与平地由 Gap Teacher 提供确定性动作，高台由 Platform Teacher 提供；训练端按地形分配标签，
不把障碍类型、台高、沟宽或特权扫描直接传给 Student。两份 Teacher 保持各自的 533/531 维输入和原扫描方式。
训练更新使用动作模仿损失。环境奖励和跨越指标用于评估。Student 输入为无相位本体历史 265 维（含三轴速度指令）及四帧深度 `[1,4,48,64]`，
历史取 0/80/160/240 ms；固定采样动作标准差 0.05，推理取动作均值。模型继续接收前后、横移、转向和零指令，
但蒸馏不会自动补齐 Teacher 本来就不擅长的动作，需单独验证零指令和左右横移。

共用相机位置 [0.24, 0, 0.10] m、俯角 25°、垂直视场 90°，兼顾低地沟沿与前方高台上沿；
保留 5 mm 深度噪声和 1% 像素置远。这是一套待验证实机适配的仿真相机配置。
导出的 ONNX 使用独立协议 `dog27_gap_platform_depth_v1`，不会被 RC27 误当成梅花桩模型。

### 训练与演示

以下命令显式指定当前配置默认使用的两份 Teacher。[训练配置](src/tasks/velocity/config/dog27/gap_platform/obstacle_student_env_cfg.py) · [蒸馏代码](src/tasks/velocity/config/dog27/gap_platform/obstacle_student_runner.py) · [ONNX 演示 GUI](sim2sim/dog27/gap_platform/gap_platform_sim2sim.py)

```bash
DOG27_GAP_TEACHER=artifacts/dog27_gap_teacher/80cm_seeded/model_4800.pt \
DOG27_PLATFORM_TEACHER=artifacts/dog27_platform_teacher/model_1400.pt \
PYTHONPATH=. python scripts/train.py Dog27-Gap-Platform-Student --env.scene.num-envs 128
```

<a id="platform-blind"></a>

## 盲爬高台 · Dog27-Platform-Blind

### 观测构造

- **Actor（265 维）**：B，各项 5 帧，腿角相对正常站姿。
- **Critic（266 维）**：Cₜ（射线起点额外抬高 0.90 m）→ `platform_edge`（3，台沿在机身平面坐标系中的两个分量和台高）。
- **Teacher**：独立 PPO。Critic 的输入与高台 Teacher 的特权组一致，部署的盲爬 Actor 只读取本体。

### 地形、观测与速度指令

- 环境中只有一个垂直高台，从台下起步。Actor 接收 **265 维本体历史**，包含机身角速度、重力投影、三轴速度指令、腿角残差、腿速、轮速和上次策略动作，各项堆叠五帧。
- Critic 接收 **266 维特权观测**，含抬高起点的高度扫描及台沿和台高信息。推理仅使用 Actor。物理采用 CG 求解器。
- 指令范围为前后 −0.45～0.75 m/s、横移 ±0.30 m/s、转向 ±0.8 rad/s。约 65% 回合采样专项直行登台，其余回合练习手动接管，包含零指令、单轴前后、横移和转向。零指令时仍运行策略，由策略输出轮腿动作。

### 奖励与防掉头

| 项 | 设计 |
| --- | --- |
| 基础运动与静止 | 沿用高台 Teacher 的速度跟踪和通用静止设置。保留纯转向、纯横移时的跟踪和串轴惩罚。 |
| 前轮登台 | 接近台沿且后轮仍可支撑时奖励有效抬升，前双轮首次支撑发放一次奖金。 |
| 后轮登台与完成 | 前轮搭上后计入后轮抬升与首次支撑。四轮先后确认台面支撑，保持在台面内且机身直立 0.10 s 时锁存完成。 |
| 攀爬姿态 | 在有效攀爬区间按进度放宽抬头姿态和俯仰角速度，仍约束横滚。 |
| `platform_straight_ascent`（−2） | 正向指令大于 0.10 m/s、横移和转向指令接近零，并且处于接近或尚未完成的攀爬阶段时，惩罚掉头和过度后退。后退超过 0.10 m/s 才扣，给短暂重心调整留余量。 |

### 课程、指标与演示

- 高度 **10–100 cm**，每级 **5 cm**。专项回合连续两次成功升一级、三次有效失败降一级。失败要求确有尝试，未接近或未尝试的回合不计入成功率分母。查看 `ascent_mean_height_m`、`ascent_level_100cm_fraction`、`ascent_evaluated_episodes` 和 `ascent_success_rate`。
- 当前课程只考核上台。要验证某一高度的能力，锁定台高并从台下固定起点重复测试。
- [配置](src/tasks/velocity/config/dog27/platform_blind/env_cfg.py) · [PPO](src/tasks/velocity/config/dog27/platform_blind/rl_cfg.py) · [直线上台奖励](src/tasks/velocity/config/dog27/platform_blind/mdp/rewards.py) · [共享课程](src/tasks/velocity/config/dog27/gap_platform/mdp/platform_training.py) · [PT 演示 GUI](sim2sim/dog27/platform_blind/platform_blind_gui.py)

```bash
python sim2sim/dog27/platform_blind/platform_blind_gui.py --checkpoint /path/to/model.pt --height-cm 70
```

GUI 用 W/S 前后、A/D 横移、Q/E 转向。高度滑条覆盖 10–100 cm，切换高度会回到台前。

<a id="recovery"></a>

## 倾倒恢复 · Dog27-Recovery

### 观测构造

- **Actor（230 维）**：B 移除 `command(3)`，并把末尾 `actions(16)` 换为实际执行的腿位置目标相对默认目标的残差（12）。保留四轮速度观测，每帧 46 维、各项 5 帧。
- **Critic（256 维）**：Cₜ 移除 `command(3)`，同样替换末尾动作项（16 → 12）。保留高度扫描、机身线速度、四轮腾空时间、接触状态和接触力。
- **Teacher**：独立 PPO。

### 地形、初始状态与观测

- 在平地、10 cm 楼梯和斜坡训练。三个地形列使用相同配置占比。训练时随机机身朝向以及倾倒轴，覆盖前后、左右、中间方向和倒扣。
- 起始姿态约 7% 为接近直立（0–10°），15% 接近倒扣（165–180°），其余覆盖 60–165°。斜坡样本有预设难度行；当前无按成功率升降级的课程。
- Actor 无速度指令和周期相位，接收本体历史，并用最近实际执行的腿位置目标残差替换上一帧原始动作项。Critic 继承地形和接触等特权数据，相应去掉速度命令。
- 只有 12 个腿位置动作，轮子无主动速度指令。关节目标先裁剪到软限位，目标变化限制为 **2.5 rad/s**，重置后前 **0.30 s** 以实测姿态作为目标。执行器配置限制髋/小腿组 **12 Nm**、大腿 **40 Nm**，轮执行器上限 **3 Nm**。

### 奖励、终止与演示

| 奖励项 | 权重 | 用途 |
| --- | ---: | --- |
| `upright` / `stand` / `stable` | +1.2 / +3 / +1.5 | 引导翻正、撑起并接近站姿，奖励稳定恢复 |
| `standing_spin` / `standing_drift` / `standing_target_rate` | −0.40 / −0.35 / −0.25 | 约束站起来后的旋转、平移和腿目标变化 |
| `effort` / `action_rate` / `joint_limits` / `body_spin` | −0.60 / −0.06 / −2 / −0.04 | 约束出力、动作变化、关节超限和机身旋转 |

每回合 8 s，超时或越出训练区域终止。用 `recovered` 和起立后的漂移、角速度对比不同倒姿下的效果。GUI 可切地形、调倾倒角、方向和朝向。[任务配置](src/tasks/velocity/config/dog27/recovery/recovery_env_cfg.py) · [验证脚本](sim2sim/dog27/recovery/recovery_sim2sim.py)

<a id="biped"></a>

## 双轮站立与二次训练 · Dog27-Biped

### 观测构造

- **第一阶段 Actor（275 维）**：B → `biped_mode[mode, progress]`（2）。每帧 55 维、各项 5 帧。两个字段分别表示目标支撑模式与姿态过渡进度。
- **第一阶段 Critic（78 维）**：C₀ → `biped_mode`（2）。无高度扫描。
- **第二阶段**：轨迹优化用同一 Actor 本体输入生成回放并候选搜索。使用优化轨迹做动作监督的策略仍沿用该 Actor 输入，监督目标来自优化轨迹；动作监督本身不需要 Critic。后轮轨迹和优化评估指标只用于离线训练与筛选。

### 指令、观测与站立阶段

- 从四轮正常站姿切到双后轮支撑。模式命令和过渡进度作为观测输入，替代基础平地配置的周期相位，Actor 为 **275 维**。策略输出腿位置残差和轮速动作。参考姿势用于奖励中的姿态目标和腿位置残差基准，动作由策略输出。
- 起身先过渡到屈腿支撑，后轮支撑条件满足后逐步伸展。下落先经过屈腿姿势，再放回前轮。切换期间速度指令归零。
- 四轮模式可控前后、横移、转向。双轮模式可控前后（±0.50 m/s）及转向（±0.60 rad/s）。训练重置约 75% 从四轮姿态开始，其余从屈腿支撑和双轮站姿开始，以便练习过渡和稳态。无自动升降级课程。

### 第一阶段 · 基础 PPO

| 奖励组 | 主要权重与作用 |
| --- | --- |
| 姿态与支撑 | `orientation` +5、`height` +2、`pose` +1、`rear_support` +0.5。 |
| 起身和平衡 | `front_clearance`、`balance`、`rear_leg_extension` 各 +1.5，分别鼓励前轮抬起、质心落在后轮支撑附近、后腿伸展。 |
| 运动追踪 | `planar_tracking` +3、`yaw_tracking` +1.5，按姿态有效性调节。 |
| 近零指令 | `idle_motion` −1，约束机身平移、转动、腿速和轮速，原始代价上限 8。另有 `idle_action_jerk` −0.25，约束动作二阶差分。 |
| 严格零指令 | `zero_pose` −1，惩罚与当前模式参考角的偏差。另有 `zero_planar` +1、`zero_yaw` +1、`zero_wheel_roll` +0.35。两种模式都在过渡到位后生效。 |
| 继承约束 | 保留平地环境的动作变化和关节限位惩罚。 |

训练每回合 24 s。验证时分别看普通四轮起步后能否连续保持有效双轮平衡 0.30 s，以及站定后的零指令漂移和前进、后退、转向追踪。

### 第二阶段 · 轨迹优化与策略再训练

- 以已有双轮站立策略为起点，记录持续前进的仿真轨迹。优化重点是前进时原有的速度断续和姿态抖动。
- [轨迹优化脚本](scripts/dog_27/trajectory/optimize_biped_trajectory.py) 在仿真中搜索受限的后轮驱动和差速残差，用多次回放对比原轨迹和候选。验收检查速度追踪误差、速度变化 RMS、姿态角速度 RMS、低速占比及轨迹有效性，并将轨迹和指标一起保存为 NPZ。
- 优化轨迹用于第二阶段策略再训练。仓库中可见 `model_2800_upright_forward_steady.pt` 和 `model_2800_forward_trajectory_bc.pt`，评估时记录具体文件。轨迹脚本的输出是数据，GUI 加载 PT 策略并由该策略接管运动和零指令控制。

[训练配置](src/tasks/velocity/config/dog27/biped/biped_env_cfg.py) · [PT 演示 GUI](sim2sim/dog27/biped/biped_gui.py)。按 B 切换四轮与双轮状态，W/S 前后、Q/E 转向，四轮时可用 A/D 横移。

<a id="greeting"></a>

## 三轮支撑打招呼 · Dog27-Greeting

`Dog27-Greeting` 在平地用 PPO 训练单指令打招呼。每次触发先调整重心（0.35 s），再用另外三轮支撑并抬起右前轮（0.55 s），前后往返挥动两次（1.60 s），最后收腿（0.55 s）并恢复四轮默认站姿。整段约 3.05 s。待机和动作阶段都由策略输出轮腿动作。

### 观测、动作与奖励

| 模块 | 训练设计 |
| --- | --- |
| Actor | 每帧 52 维，共 5 帧、260 维。按机身角速度、重力投影、腿角残差、腿速、轮速、上次策略动作、打招呼状态 `[active, progress]` 拼接各项历史。 |
| Critic | 单帧 75 维。含 Actor 的同类观测，并在腿速后插入机身线速度、四轮腾空时间、接触状态及接触力。 |
| 动作 | 12 个腿位置残差和 4 个轮速目标。腿目标受软限位与 4 rad/s 变化速率约束。 |
| 抬腿与挥手 | 按轮胎底部离地高度惩罚高度误差（−6）和挥手轮触地（−2）。另外三轮同时着地时，按离地高度和机身高度给抬腿奖励（+3），按轮端前后轨迹给挥手奖励（+6）。最终单次前后行程约 6.5 cm。 |
| 平衡与防下蹲 | 约束质心落在三轮支撑区内（−2），并惩罚支撑腿运动、轮子滑移及机身晃动。机身参考高度待机约 47.7 cm、打招呼时约 45.2 cm。低于 42 cm 额外扣分，低于 34 cm 判失败。 |
| 零指令 | 四轮着地加分（+1.5），默认腿角误差扣分（−16），同时约束机身漂移、角速度及轮腿速度。 |

### 课程与评估

训练回合 18 s。先练 **12 cm** 抬腿和三轮支撑，按默认每轮 24 个策略步计算，从约第 **300** 轮到第 **2200** 轮逐渐提高到 **25 cm**，同时打开挥手轨迹奖励、增大挥幅并收紧支撑稳定约束。日志里可用 `target_lift_height_m` 查看课程目标、`supported_clearance_m` 查看三轮支撑时的抬腿高度、`wave_on_target` 查看符合支撑和高度要求的轨迹命中帧。配置及完整奖励权重见 [greeting_env_cfg.py](src/tasks/velocity/config/dog27/greeting/greeting_env_cfg.py)。

### 训练与演示

在项目根目录运行训练命令。

```bash
python -m scripts.train Dog27-Greeting --env.scene.num-envs 4096
```

权重保存到 `logs/rsl_rl/dog27_greeting/`。指定本次训练的 PT 打开 [网页演示](sim2sim/dog27/greeting/greeting_gui.py)，点击「打一次招呼」或按 **H** 触发。

```bash
python sim2sim/dog27/greeting/greeting_gui.py --checkpoint /path/to/model.pt
```

<a id="side-roll"></a>

## 单指令侧滚 · Dog27-SideRoll

### 观测与动作

- **Actor（260 维）**使用 B 去掉三轴速度命令，末尾加入 `side_roll[active, progress]`，各项堆叠 5 帧。
- **Critic（75 维）**使用 C₀ 去掉三轴速度命令，末尾加入同样的侧滚状态，单帧读取机身线速度、轮接触、腾空时间和接触力。训练使用独立 PPO。
- 策略持续输出 12 个腿位置残差和 4 个轮速目标。腿位置尺度为 1.20，目标变化上限 4.5 rad/s，受软限位约束。髋和小腿、大腿、轮的执行器上限分别为 14、42、8 Nm。

### 阶段、奖励与成功判定

| 阶段 | 设计 |
| --- | --- |
| 待机 | 四轮支撑、抑制机身与轮腿运动，并回到默认腿角。默认角均方误差的基础权重 −12，待机额外 −24，合计 −36。 |
| 准备（前 0.50 s） | 用高度跟踪引导下蹲，机身高度目标最多降低 13 cm。 |
| 翻滚（2.55 s 内完成） | 按重力投影展开角度，分段目标依次为 90°、180°、270°、360°。Smooth L1 惩罚角度落后（−2），新进度给分（+5），反转扣分（−2）。首次通过前三个里程碑分别奖励 +0.6、+1.2、+1.2。允许侧面和背面接触地面。 |
| 翻正与恢复 | 累计旋转达到约 348.5° 且机身翻正，发放一次性 +2.5 并启动恢复。四轮同时接地、翻正角度与机身高度达标、腿角 RMS 误差低于 0.12 rad、机身线速度低于 0.20 m/s、角速度低于 0.50 rad/s、轮速 RMS 低于 1.5 rad/s，连续满足 0.20 s 后发放站稳奖励。 |

单次指令窗口为 3.75 s。未在 2.55 s 内达到整圈判定会触发失败终止，成功恢复奖励只在整圈之后生效。训练在平地自动采样触发，无升降级课程。用 `roll_passed_90/180/270`、`roll_full_turn` 和 `roll_completed` 分别检查翻转进度、整圈和站稳。[训练配置](src/tasks/velocity/config/dog27/side_roll/side_roll_env_cfg.py)

### 训练与演示

已由用户回放确认效果的演示权重为 `logs/dog_27/side_roll/model_3000.pt`。

```bash
python -m scripts.train Dog27-SideRoll --env.scene.num-envs 4096
python sim2sim/dog27/side_roll/side_roll_gui.py --checkpoint logs/dog_27/side_roll/model_3000.pt
```

打开网页后按 **H** 或点击「侧滚一次」。[PT 演示脚本](sim2sim/dog27/side_roll/side_roll_gui.py)

<a id="side-flip"></a>

## 侧空翻 · Dog27-SideFlip

[任务注册](src/tasks/velocity/config/dog27/side_flip/__init__.py) · [命令、奖励与各阶段配置](src/tasks/velocity/config/dog27/side_flip/side_flip_env_cfg.py) · [演示](sim2sim/dog27/side_flip/side_flip_gui.py) · [稳定性评估](scripts/dog_27/evaluation/eval_side_flip_stability.py)

侧空翻绕机身前向轴旋转。与上一节的地面侧滚不同，策略要先蹬地离开地面，再以轮子首次触地并站稳。代码沿用 `side_roll` 作为单次动作的命令键。后空翻也复用这套接口，旋转方向改为绕机身负 Y 轴。

### 两类空翻共用的观测与动作

| 输入 | 组成 |
| --- | --- |
| Actor，255 维 | 每帧角速度 3、投影重力 3、腿关节位置 12、腿关节速度 12、轮速 4、上次动作 12、动作命令 5。每项各存 5 帧，共 51×5。 |
| 动作命令，5 维 | 动作是否激活、归一化经过时间、是否腾空、是否进入落地阶段、累计转角除以一周。最后一项在待机时清零。 |
| Critic，80 维 | 使用当前帧，额外获得机身线速度、轮子离地时间、接触状态和接触力，以及 6 维飞行状态。 |
| 飞行状态，6 维 | 机身离地高度、全身质心高度、质心三轴线速度、当前腾空时间。 |

策略每 20 ms 输出 12 个腿关节位置残差，动作缩放为 1.20，轮速目标固定为零。髋和小腿的力矩上限与饱和力矩均为 33 N·m。部署时需要同步维护动作阶段和累计角度，仅提供一个触发按键无法构成完整观测。

### 首次触地与站稳判定

1. 正常起跳要求腾空至少 0.16 s。带预置转角的辅助起始样本使用 0.02 s 下限，统计起跳能力时应单独看正常起跳。
2. 首次触地时须有轮子支撑、机身和腿未触地、累计转角距一周小于 0.65 rad，且机身系投影重力的 z 分量小于 −0.80。通过后进入落地阶段。
3. 四轮同时支撑且无机身或腿触地，重力 z 分量小于 −0.94，站高误差小于 8 cm，腿关节相对默认角的均方根误差小于 0.16 rad。线速度模长低于 0.30 m/s、角速度模长低于 0.75 rad/s、轮速均方根低于 2 rad/s，连续满足 0.20 s 才记一次站稳成功。

### 五个训练阶段

| 任务 ID | 训练目标与主要变化 |
| --- | --- |
| `Dog27-SideFlip` | 从零训练。辅助重置概率在 36,000 步内从 25% 降至 15%，让策略先有机会练到后半圈和落地。 |
| `Dog27-SideFlip-Stable` | 关闭辅助重置，从开始就要求完整翻转。加入航向约束，触地质量权重 4，成功权重 12。 |
| `Dog27-SideFlip-EarlyHeading` | 对翻转早期的偏航增加 −12 权重，减少落地前已经积累的方向偏差。 |
| `Dog27-SideFlip-Aligned` | 早期偏航权重改为 −16，保向成功奖励权重 5。 |
| `Dog27-SideFlip-DefaultIdle` | 保留前一阶段的翻转奖励。训练回合延至 27 s，纯待机回合占 6%。待机姿态、运动、动作突变、目标偏离默认角的权重依次为 −95、−2、−3、−3。 |

### 训练、回放与评估

第一阶段从零开始。后续每个阶段使用上表前一阶段的检查点初始化。以下示例展示首尾两步，最后一步的 200 轮是显式指定的微调长度。

```bash
PYTHONPATH=. python scripts/train.py Dog27-SideFlip --env.scene.num-envs 4096
PYTHONPATH=. python scripts/train.py Dog27-SideFlip-DefaultIdle --env.scene.num-envs 4096 \
  --init-checkpoint /path/to/aligned/model_999.pt --agent.max-iterations 200
python sim2sim/dog27/side_flip/side_flip_gui.py
python scripts/dog_27/evaluation/eval_side_flip_stability.py logs/dog_27/side_flip/model_199.pt --idle-seconds 25
```

演示默认加载 `logs/dog_27/side_flip/model_199.pt`，按 H 触发。评估时分别记录待机峰值速度、动作最大跳变、起跳数、站稳数、触地和最终的水平位移与航向误差。站稳成功允许一定转向，判断是否接近原地翻需要同时查看位移和航向。

<a id="backflip"></a>

## 后空翻 · Dog27-Backflip-Arc

[任务注册](src/tasks/velocity/config/dog27/backflip/__init__.py) · [起跳与收腿](src/tasks/velocity/config/dog27/backflip/backflip_arc_env_cfg.py) · [自碰撞课程](src/tasks/velocity/config/dog27/backflip/backflip_clean_env_cfg.py) · [待机分支](src/tasks/velocity/config/dog27/backflip/backflip_arc_idle_env_cfg.py) · [演示](sim2sim/dog27/backflip/backflip_ppo_demo.py)

### 第一阶段 · 从站立学会完整后翻

沿用[空翻观测和落地判定](#side-flip)。Arc 关闭辅助腾空重置，从站立起跳。训练同时关注离地时能获得多少旋转、空中如何收腿避免自碰撞，以及首次触地后能否站稳。

| 额外奖励 | 权重 | 生效条件与目标 |
| --- | ---: | --- |
| `pitch_push` | 5 | 蹬地且轮子仍有支撑时，同时奖励质心向上速度、后翻角动量和合适的抬头角。 |
| `takeoff_arc` | 5 | 离地瞬间，根据质心高度、竖直速度、俯仰角动量和转动惯量估计可转角度，并考虑抬头角和角速度。 |
| `arc_pose` | 5 | 腾空、尚未触地且无自碰撞时，按正向旋转进度奖励对收腿参考姿态的跟踪。 |

离地估算把质心回到 0.30 m 作为弹道终点，最多估计 0.65 s，前 0.16 s 用离地惯量，余下时间用收腿惯量。它用于引导起跳，真实首次触地还取决于各腿的位置。可对照 `launch_turn_proxy_rad`、`launch_pitch_deg` 和实际落地转角定位问题。

收腿参考由 [Dog27 本体姿态搜索](scripts/dog_27/trajectory/search_backflip_tuck.py) 得到。转过 0～100° 时从起始姿态经中间姿态收紧，100～240° 保持收腿，240～315° 反向展开。参考只参与奖励，关节目标始终由策略输出。

### 自碰撞课程和验收

接触检测覆盖每个物理子步，检查接触标记、负距离和接触力历史。普通站稳成功之外，`clean_success` 还要求本次动作没有检测到自碰撞，且首次落地转角在 345～375°。检查小腿是否互撞时，应同时看 `attempt_self_hit` 和 `clean_success`。

每次统计至少 64 次尝试后，站稳率达到 60% 时约束强度增加 0.025，低于 35% 时降低 0.05，其余保持不变，范围为 0～1。训练早期允许有自碰撞的落地获得部分回报，后期逐渐提高无碰撞完成的相对收益。

### 第二阶段 · Dog27-Backflip-Arc-Idle

从 Arc 检查点初始化，冻结翻转网络和观测归一化统计量。待机网络只读前 170 维本体历史，即 34×5，隐藏层为 128、64，输出 12 维并用 `0.24 × tanh` 限幅。最新命令的激活位超过 0.5 时使用翻转网络，否则使用待机网络。归档 PT 中的两个分支分别负责这两种行为。

训练回合长 12 s，纯待机和长等待采样参数均为 0.30，最长等待 6 s。成功落地后继续采样，检查翻完能否重新站定。新增 `hold_cost` 和 `hold_quiet` 权重分别为 −1、+1，记录漂移、最大关节偏差、目标跳变和翻后安静程度。固定学习率 5×10⁻⁵，默认 600 轮，每 50 轮保存。

```bash
PYTHONPATH=. python scripts/train.py Dog27-Backflip-Arc --env.scene.num-envs 4096
PYTHONPATH=. python scripts/train.py Dog27-Backflip-Arc-Idle --env.scene.num-envs 4096 \
  --init-checkpoint /path/to/arc/model_4500.pt
python sim2sim/dog27/backflip/backflip_ppo_demo.py
```

按 H 触发后空翻。演示默认加载 `logs/dog_27/backflip/model_450.pt`，也可通过 `--checkpoint` 指定单分支 Arc 或双分支 Arc-Idle。两类空翻跨阶段初始化都用 `--init-checkpoint`，同一阶段恢复训练用 `--agent.resume`，两者互斥。

<a id="randomization"></a>

## 域随机化与观测噪声汇总

下表是训练配置；play通常关闭观测噪声并去掉部分事件，不能用play表现代表带随机化训练的逐回合成功率。

| 项目 | 普通地形/高墙/梅花桩默认 | 姿态/窄轮距/跳跃差异 |
| --- | --- | --- |
| 轮地摩擦 | 0.3～1.6，各环境启动采样 | 继承，按各任务play设置关闭 |
| 质量/惯量 | 约0.9～1.1倍，通过pseudo_inertia一致变化 | 继承 |
| 质心XYZ | 各±5cm | 姿态/跳跃X/Y±1.5cm、Z±1cm；窄轮距继承基线 |
| Kp/Kd | 0.8～1.2倍 | 继承；表中的80/2是标称值 |
| 电机强度 | 0.9～1.1倍 | 继承 |
| 编码器偏置 | ±0.015rad | 继承 |
| 电机命令延迟 | 0～4物理步，即0～20ms，每控制步更新 | 继承；play跳跃明确关闭延迟 |
| 外部推扰 | 每5～6s：XY±0.5、Z±0.4m/s；roll/pitch±0.52、yaw±0.78rad/s | 姿态/窄轮距关闭；跳跃仅地面每8～12s XY±0.5m/s |
| 关节被动摩擦随机化 | 普通任务无独立新增项 | 跳跃额外0～0.04 |
| 初始姿态/位置 | 按各地形重置函数随机 | 姿态正常站姿开始；窄轮距两侧出生；跳跃根位置/朝向和速度随机 |
| 视觉随机化 | 梅花桩与联合视觉 Student | 深度5mm噪声、1%像素置远；RC27固定桩位 |

基础Actor观测加性均匀噪声：角速度±0.2、重力方向±0.05、腿角±0.01rad、腿速±1.5rad/s、轮速±1rad/s。
命令和上次动作不加此类噪声。Critic不加这些观测噪声。
启动随机化、重置随机化、间隔推扰是不同机制：启动项不会默认每回合重新采样。

<a id="training"></a>

## PPO、运行命令与断点注意事项

共同PPO骨干：ELU、观测归一化、MLP512/256/128（视觉Actor额外CNN）；每轮24步，每5个epoch、4个minibatch，
学习率5e−4、自适应KL调度，clip0.2、gamma0.99、lambda0.95、entropy0.005、desired_KL0.01，value_loss_coef1。
普通max_grad_norm0.5，跳跃1.0。下列 PPO 基线通常每100轮保存；普通初始动作std0.6，跳跃/梅花桩Teacher 0.4，窄轮距继承桥任务0.25。

| 任务 | 默认最大轮数 | 默认实验目录 |
| --- | --- | --- |
| Dog27-Rough-Blind | 10001 | `logs/rsl_rl/dog27_blind_velocity/` |
| Dog27-Flat-Posture | 10001 | `logs/rsl_rl/dog27_flat_posture/` |
| Dog27-RunJump | 40000 | `logs/rsl_rl/dog27_standing_jump_distance/` |
| Dog27-Narrow-Velocity | 20000 | `logs/rsl_rl/dog27_narrow_velocity/` |
| Dog27-High-Wall | 10001 | `logs/rsl_rl/dog27_high_wall/` |
| Dog27-RC27-Stones-Teacher | 10001 | `logs/rsl_rl/dog27_rc_stones_teacher/` |
| Dog27-RC27-Stones-Student | 10001 | `logs/rsl_rl/dog27_rc_stones_student/` |
| Dog27-AME-Stones-Random | 10001 | `logs/rsl_rl/dog27_ame_stones_random/` |
| Dog27-Backflip-Arc | 10001 | `logs/rsl_rl/dog27_backflip_arc/` |
| Dog27-Backflip-Arc-Idle | 600 | `logs/rsl_rl/dog27_backflip_arc_idle/` |
| Dog27-SideFlip | 10001 | `logs/rsl_rl/dog27_side_flip_33nm/` |
| Dog27-SideFlip-Stable | 10001 | `logs/rsl_rl/dog27_side_flip_33nm_stable/` |
| Dog27-SideFlip-EarlyHeading | 10001 | `logs/rsl_rl/dog27_side_flip_33nm_early_heading/` |
| Dog27-SideFlip-Aligned | 10001 | `logs/rsl_rl/dog27_side_flip_33nm_aligned/` |
| Dog27-SideFlip-DefaultIdle | 10001 | `logs/rsl_rl/dog27_side_flip_33nm_default_idle/` |

从项目根目录启动，例如：

```bash
PYTHONPATH=. python scripts/train.py Dog27-Rough-Blind --env.scene.num-envs 8192 --agent.resume False
PYTHONPATH=. python scripts/train.py Dog27-Flat-Posture --env.scene.num-envs 8192 --agent.resume False
PYTHONPATH=. python scripts/train.py Dog27-RunJump --env.scene.num-envs 8192 --agent.resume False
PYTHONPATH=. python scripts/train.py Dog27-Narrow-Velocity --env.scene.num-envs 8192 --agent.resume False
PYTHONPATH=. python scripts/train.py Dog27-High-Wall --env.scene.num-envs 8192 --agent.resume False
PYTHONPATH=. python scripts/train.py Dog27-RC27-Stones-Teacher --env.scene.num-envs 4096
DOG27_RC_STONES_TEACHER=/absolute/path/model_XXXX.pt \
  PYTHONPATH=. python scripts/train.py Dog27-RC27-Stones-Student --env.scene.num-envs 4096
```

续训需PT，ONNX不能恢复完整策略训练状态。指定 `--agent.resume True`、`--agent.load-run <运行目录名或正则>`、
`--agent.load-checkpoint <模型文件名或正则>`；匹配范围在当前experiment目录下，不是随意一个绝对模型路径。
**当前RSL-RL续训的max-iterations表示追加轮数**：若从900轮继续到10001，传9101，而不是再传10001。

普通VelocityOnPolicyRunner保存策略、Critic、优化器、迭代与common_step_counter，但没有保存每环境terrain_levels、
连胜/连败、逐墙状态和累计日志。重启后这些环境状态重新初始化，不能把重启前后的课程平均值直接当成策略退步。
JumpRunner另外保存/恢复全局jump_curriculum，因此跳跃课程的续训行为不同。
普通任务目录中的 `policy.onnx` 会随保存覆盖为最新导出；它不一定对应同目录任意一个 `model_N.pt`。
需要比较模型时，应从指定PT重新导出并做相同输入输出数值校验，不能仅凭文件名或维度认为二者匹配。

<a id="legacy"></a>

## 历史任务、已移除项与当前未完成适配

### 辅助配置的观测构造

| 任务 | Actor | Critic | Teacher |
| --- | --- | --- | --- |
| 平地共享配置（未注册） | B 的 `command` 后插入相位（2），各项 5 帧，共 275 维 | C₀ 的 `command` 后插入相位（2），共 78 维 | 供其他动作复用 |

旧桥任务已取消注册，当前窄轮距训练使用 `Dog27-Narrow-Velocity`。

- 通用地形旧ONNX275维（B＋相位）与当前265维模型需分清；现有模型不会随着源码修改自动改变。
- stair_lane/stair_lane20以及它们的强制直行、中心对齐、停滞/登顶奖励，不在当前通用任务配置中。
- 通用地形额外yaw_rate_error已随基线恢复移除；跳跃专用heading/yaw成本仍存在，两者不是同一项。
- 姿态任务已去掉的零指令额外动作变化/轮速目标惩罚，不等于跳跃自己的zero_command_wheel_action也被删除。
- 视觉任务当前相机为通用深度模型，D435i模式内参、帧率、延迟、真实安装外参尚待按硬件校准，不应直接当成已完成sim2real。
- RC27 当前已支持四帧视觉 Student 热切换。单模型的零指令站稳、倒车、转向与完赛自动停尚未训练或接入；入口对准和出口接管使用地形模型。

<a id="source"></a>

## 关键源文件导航与核对方式

- [任务注册](src/tasks/velocity/config/dog27/__init__.py)、[跳跃注册](src/tasks/jump/config/dog27/__init__.py)
- [共同基础环境](src/tasks/velocity/velocity_env_cfg.py)、[Dog27基础覆盖](src/tasks/velocity/config/dog27/locomotion/env_cfgs.py)
- [基础轮腿奖励](src/tasks/velocity/config/yqz_000/mdp/wheel_rewards.py)、[TPin3核](src/tasks/jump/mdp/tpin3_kernels.py)
- [普通课程v2](src/tasks/velocity/config/dog27/locomotion/mdp/performance_curriculum.py)、[分地形统计](src/tasks/velocity/config/dog27/locomotion/mdp/terrain_diagnostics.py)
- [高墙几何和逐轮判定](src/tasks/velocity/config/dog27/locomotion/mdp/stair_lane.py)、[独立高墙课程](src/tasks/velocity/config/dog27/high_wall/mdp/high_wall.py)
- [窄轮距](src/tasks/velocity/config/dog27/narrow_velocity/mdp/narrow_velocity.py)、[轮胎包络](src/tasks/velocity/config/dog27/locomotion/mdp/wheel_geometry.py)
- [姿态命令/奖励](src/tasks/velocity/config/dog27/posture/mdp/posture.py)、[跳跃命令](src/tasks/jump/mdp/commands.py)
- [视觉地形/图像/奖励](src/tasks/velocity/config/dog27/stones/mdp/stones_vision.py)、[视觉导出](src/tasks/velocity/config/dog27/stones/stones_runner.py)

核对一项奖励，应先加载最终任务配置，检查 `cfg.rewards`，再看其func和params，不要只看父类或README历史描述。
核对观测，应同时检查任务项顺序、history_length、噪声/scale、ONNX输入列表、参考角和动作尺度。
课程最大等级只表示当前某些环境正在训练该难度，不是整个模型已稳定通过；累计成功率混合不同高度，也不是固定障碍独立测试成功率。
