# Dog27 任务设计总览

更新日期：2026-11-17。本文以当前本地代码的**最终生效配置**为准；配置继承展开后再列奖励，不把旧版本和未启用项当成当前实现。

原有五类任务为：通用地形、站立/低趴、跳跃、窄轮距、高墙。刚新增的视觉梅花桩也一并收录，再加独立的沟壑和高台 Teacher，本文覆盖**八类任务**。
旧 `Dog27-Narrow-Bridge` 与调试用 `Dog27-Flat-Blind` 放在历史/辅助说明中，不混入当前主任务。
本文件是设计说明，不是服务器实时训练状态；本地修改、服务器部署与旧checkpoint的配置可能不同。

## 1. 任务索引与部署接口

| 用途 | 训练任务ID | Actor输入 | Critic输入 | 训练回合 | 实验目录（logs/rsl_rl/下） |
| --- | --- | --- | --- | --- | --- |
| 通用特殊地形 | Dog27-Rough-Blind | 265 | 263 | 20s | dog27_blind_velocity |
| 站立/低趴 | Dog27-Flat-Posture | 285 | 80 | 30s | dog27_flat_posture |
| 站立跳高/跳远 | Dog27-RunJump | 275 | 85 | 20s | dog27_standing_jump_distance |
| 窄轮距移动 | Dog27-Narrow-Velocity | 265 | 264 | 20s | dog27_narrow_velocity |
| 独立高墙 | Dog27-High-Wall | 265 | 263 | 20s | dog27_high_wall |
| 梅花桩 Teacher | Dog27-RC27-Stones-Teacher | 539（265本体＋274特权） | 274 | 25s | dog27_rc_stones_teacher |
| 沟壑 Teacher | Dog27-Gap-Teacher | 533（265本体＋268特权） | 268 | 20s | dog27_gap_teacher |
| 高台 Teacher | Dog27-Platform-Teacher | 531（265本体＋266特权） | 266 | 20s | dog27_platform_teacher |
| 梅花桩 Student | Dog27-RC27-Stones-Student | 265本体＋4×48×64深度图 | 274特权组供冻结Teacher使用 | 25s | dog27_rc_stones_student |

### 1.1 共同的时间、坐标和动作约定

- 物理步长 `0.005s`（200Hz），控制降采样4，策略步长 `0.02s`（50Hz）。
- `vx/vy` 是机身坐标系平面速度，单位m/s；`yaw` 指令实际为偏航角速度，单位rad/s，不是目标世界朝向。
- 基础本体观测不直接给Actor机身线速度、轮地接触、世界位置或高度扫描。这些通常只供Critic或奖励/课程使用。
- 输出16维：12条腿关节位置残差＋4个轮关节速度动作。上次动作观测是原始策略输出，不是PD扭矩，也不是缩放后的目标值。
- **观测关节顺序**：FR、FL、RR、RL，每腿hip/thigh/calf；轮速观测同为FR、FL、RR、RL。
- **当前mjlab动作顺序**：由执行器匹配后按URDF自然关节顺序解析；腿为FL、FR、RL、RR，每腿hip/thigh/calf，随后轮为FL、FR、RL、RR。
  `preserve_order=True` 不能替代检查实际 `target_names`；部署必须按导出合同映射。上次动作也保持这个动作输出顺序。
- 历史按“每个观测项各自5帧，最旧到最新，再拼各项”排列，不是简单把5个完整帧依次拼接。

### 1.2 本体基础观测B（53维）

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

### 1.3 Critic特权观测

普通无相位地形Critic为：B的当前帧53＋机身线速度3＋187点高度扫描＋四轮腾空时间4＋接触状态4＋接触力12=263维。
扫描网格1.6×1.0m、0.1m间隔，共17×11=187点，按扫描最大距离5m缩放。
Critic通常只用当前帧、不加观测噪声；Critic里的B只是内容简称，实际项顺序请按源码/导出信息，不等同于Actor拼接顺序。

- 姿态：无高度扫描，保留相位、姿态2维，Critic共80维。
- 跳跃：无高度扫描，B＋线速度/接触/腾空/接触力＋高度/距离＋7维jump_state，共85维。
- 窄轮距：263维＋完整轮胎横向包络宽度1维=264维。
- RC27梅花桩：263维基础特权观测＋目标相对向量3维＋已踩桩标记6维＋当前路标2维=274维。Teacher看本体与特权；Student只看本体与深度。

### 1.4 共同硬件模型与参考姿势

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

### 1.5 奖励数值的读法

奖励管理器按 `r_step = dt × Σ(weight × kernel)` 计算，当前dt=0.02s。
下面表格列的是**最终权重**，不是把权重数字直接当成每回合实际收益。
一般持续奖励和跳跃事件奖励仍会乘dt；高墙、梅花桩的一次性奖励函数特意返回 `pulse/dt`，所以分别实际支付每墙+1、每桩+0.25、出口+2。
例如跳跃成功权重+200，对单步事件的实际贡献是+4，不是每次+200。

Huber(x)=0.5x²（abs(x)≤1），否则abs(x)−0.5。不同任务中“平方和”和“平方均值”不能互换。

## 2. 通用特殊地形：Dog27-Rough-Blind

配置：[env_cfgs.py](src/tasks/velocity/config/dog27/env_cfgs.py)。Actor=B×5=265，Critic=263；已去掉相位。

### 2.1 地形与速度命令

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

### 2.2 最终奖励表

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

### 2.3 当前地形课程v2

源码：[performance_curriculum.py](src/tasks/velocity/config/dog27/mdp/performance_curriculum.py)。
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

### 2.4 终止、日志与部署

超时20s；翻倒阈值70°；机身触地接触力超过10N为失败。高墙绕行不奖励、不晋级。
`Terrain/<类型>/` 记录平均/最高等级、各级占比、实际升降比例；`Course/<类型>/` 记录成功/失败/未考核与原因。
还记录上/下阶数、最长连续停滞、平滑vx/vy/yaw误差。原因标签可能重叠，不能相加当失败率。
部署：[sim2sim.py](sim2sim/dog27/sim2sim.py)、RC27模型槽；普通GUI端口默认8768，已支持占用时选择其他空闲端口。

## 3. 站立与低趴：Dog27-Flat-Posture

配置：[posture_env_cfg.py](src/tasks/velocity/config/dog27/posture_env_cfg.py)，[姿势合同](src/assets/robots/dog27/posture.py)。
仅平地，目标是正常站姿前后/侧移/转向、低趴前后/转向，低趴禁止侧移。

### 3.1 观测、姿势与命令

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

### 3.2 最终奖励表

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

### 3.3 课程、随机化与部署

没有地形/奖励课程，30s回合内学习双向姿态切换；重置从正常站立开始，不直接传送成低趴。
沿用基本域随机化，但关闭间隔推扰；质心范围减为X/Y±1.5cm、Z±1cm。软限位因子0.98以容纳2.45rad低趴参考。
部署：[posture_sim2sim.py](sim2sim/dog27/posture_sim2sim.py)，RC27用P切换姿态；独立脚本按其提示使用1/2。
PT转ONNX：[export_posture_onnx.py](scripts/dog_27/export_posture_onnx.py)。

## 4. 平地站立跳高/跳远：Dog27-RunJump

配置：[env_cfg.py](src/tasks/jump/config/dog27/env_cfg.py)，[状态机](src/assets/robots/dog27/jump.py)，
[命令/课程](src/tasks/jump/mdp/commands.py)，[奖励适配](src/tasks/jump/mdp/rewards.py)。
参考已验证TPin3的跑跳奖励核，使用普通PPO，没有GenHis。当前奖励版本 `standing_distance_balanced_v4_yaw`。

### 4.1 观测、控制和命令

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

### 4.2 状态机与成功定义

`IDLE → REQUEST → FLIGHT → RECOVERY → IDLE`；高度脉冲0.75s，整个尝试超时4s。
轮接触用当前/上一帧去抖，首次离地需初始化后已有有效地面支撑；向上速度>0.1m/s才锁存合格起跳。
首次落地时锁存距离、横移、最高高度与接触稳定性：

- 高度误差≤5cm、前向距离误差≤5cm、横向偏移≤5cm。
- 首次触地时重力XY范数<0.25、横滚俯仰角速度范数<1.5rad/s。
- 固定0.3s缓冲窗口内不再腾空、不发生失败，才最终判成功。
- **没有首次触地竖直速度硬门槛，没有缓冲期必须完全静止的硬门槛，也没有起跳前停稳硬门槛。**
- 起跳阶段以及零用户速度地面阶段启用轮刹车，防助跑/落地后滑行凑距离。
- 普通站立/移动的高度、姿势、线/角速度跟踪奖励在REQUEST/FLIGHT关闭，防止和发力腾空冲突；触地后恢复。

### 4.3 最终奖励表（已覆盖TPin3默认值）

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

### 4.4 距离/高度课程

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

### 4.5 终止、随机化与部署

相对地面机身高度<0.30m或重力XY范数>0.70为unsafe；机身/髋/大腿致命接触阈值1N，回合超时20s。
腿初始角±0.05rad；初始根速度各轴±0.5；质心X/Y±1.5cm、Z±1cm；增加关节摩擦0～0.04。
保留摩擦、质量惯量、电机强度/Kp/Kd、编码器与0～20ms延迟等随机化；8～12s只在地面施加XY±0.5m/s推扰。
部署：[jump_sim2sim.py](sim2sim/dog27/jump_sim2sim.py)，PT导出：[export_jump_onnx.py](scripts/dog_27/export_jump_onnx.py)。
JumpRunner校验独立policy_contract，并保存/恢复全局跳跃课程等级和统计；匹配275维仍不足以加载旧普通模型。

## 5. 窄轮距移动与10cm台阶：Dog27-Narrow-Velocity

配置：[narrow_velocity_env_cfg.py](src/tasks/velocity/config/dog27/narrow_velocity_env_cfg.py)，
[详细说明](src/tasks/velocity/config/dog27/README_narrow_velocity.md)。
目标是按指令移动且完整轮胎横向包络<40cm，同时能登上10cm宽台阶；不强制沿独木桥指定路线行走。

### 5.1 观测、站姿和宽度定义

Actor=B×5=265维，腿角减**内收参考角**；Critic=264维，增加真实轮胎包络宽度1维，仍保留187点高度扫描。
内收参考：FR[−0.12,0.6,−1.2]、FL[0.12,−0.6,1.2]、RR[0.12,−0.6,1.2]、RL[−0.12,0.6,−1.2]。
髋动作尺度0.08，大腿/小腿0.35。默认完整轮胎横向包络约36.76cm。

宽度不是左右轮中心距离：把轮子视为半径97mm、半厚24.5mm的圆柱，按轮轴姿态计算水平机身坐标系横向投影包络。
37cm起软惩罚，达到40cm失败；空中轮也计入。每物理子步锁存违规，但FK派生值存在一个物理步延迟，不能宣称连续时间绝对保证。

### 5.2 地形、指令与课程

50%平地＋50%宽台阶；地块12×12m，平台长3m、宽9m。
台阶环境从平台左右两侧随机出生，指令与出生侧独立。没有桥侧边界、桥中心对齐、世界X推进或完成冲刺奖励。

每3～6s采样：30%零指令；30%直行；20%原地转向；20%边走边转。
移动vx正负均衡，幅值0.15～0.8m/s；yaw正负均衡，幅值0.2～1rad/s；vy=0。

仅实际接近过台阶的回合考核。四轮触地到当前台面、直立且宽度合规，锁存登阶成功。
轮底高度容差=min(台高/2,1.5cm)，防止把最低2cm台阶旁的地面当成登顶。
两次成功升一级，三次接近但未登阶失败降一级；课程2→4→6→8→10cm，封顶10cm。play固定10cm。
**登阶只用于课程，没有登阶奖励。** 登上后继续执行速度指令。

### 5.3 最终奖励表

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

### 5.4 终止、随机化和部署

宽度≥40cm、翻倒、机身碰撞为失败；地块相对XY超±5.5m为超时重置，不扣失败项。
保留摩擦、质量/惯量、质心、电机参数/延迟、编码器、观测噪声；关闭推扰。
使用普通[sim2sim.py](sim2sim/dog27/sim2sim.py)或RC27加载265维模型，通过元数据识别内收参考和每关节尺度。
旧 `Dog27-Narrow-Bridge` 是历史路线任务，不是本节的当前窄轮距速度任务。

## 6. 独立高墙：Dog27-High-Wall

配置：[high_wall_env_cfg.py](src/tasks/velocity/config/dog27/high_wall_env_cfg.py)，
[通过判定](src/tasks/velocity/config/dog27/mdp/stair_lane.py)，[独立课程](src/tasks/velocity/config/dog27/mdp/high_wall.py)。
与混合地形分开注册、单独实验目录；创建它不会自动移除混合地形中的10%高墙。

### 6.1 几何、观测与命令

80%高墙＋20%平地。每块8×8m；3道墙宽0.8m、厚0.08m，中心间距1.8m，距出生点1.2/3.0/4.8m。
10级高度由5cm线性到30cm，初始0级。Actor=265、Critic=263，正常站姿动作尺度0.35，无新增Actor地形信息。
高墙环境固定前进采样0.25～0.55m/s；平地vx∈[−0.5,0.8]、vy∈[−0.2,0.2]、yaw∈[−0.8,0.8]，30%平地样本为零指令。
20%平地是为保留基本移动/停车训练，不是另一类高墙难度。

### 6.2 越墙判定与奖励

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

### 6.3 高度课程、终止和日志

完成至少两道且未失败终止记成功；尝试接近过墙（距墙面25cm、在墙宽附近），有效运行≥5s仍不足两道，记失败。
未接近且未发生其他失败终止的回合，不因未完成而降级。两次成功升一级、三次失败降一级，封顶30cm。
课程成功只要求两道，但奖励仍各墙一次，不能把两墙课程成功率误写成三墙完整通过率。

回合20s；相对出生点X<−0.7、X>6.5或abs(Y)>3.5按超时重置；翻倒/机身碰撞继承基础失败。
域随机化继承粗糙地形完整配置，包括5～6s间隔推扰。play固定30cm，并让几何与通过判定读取同一固定高度，关闭startup/interval随机化。
日志包括 `Terrain/high_wall/mean_level`、各级占比、逐墙累计完成率、`Course/high_wall/success/failure/unassessed_fraction_total`。
完整逐墙比例分母是本次运行的高墙回合数，混合了所有采样高度，**不是单独30cm成功率**。
部署使用普通sim2sim或RC27，输入合同与普通无相位地形一致。

## 7. 视觉梅花桩：RC27 Teacher → Student

配置：[stones_env_cfg.py](src/tasks/velocity/config/dog27/stones_env_cfg.py)，
[相机合同](src/assets/robots/dog27/stones_vision.py)，[奖励/课程](src/tasks/velocity/config/dog27/mdp/stones_vision.py)，
[详细说明](src/tasks/velocity/config/dog27/README_stones_vision.md)。
本任务当前按**真实渲染深度相机**实现，不是用高度扫描或桩坐标伪装视觉。

### 7.1 当前任务：观测与蒸馏

- **Teacher**：用 PPO 训练，不开深度相机。输入 265 维本体历史（53维×5帧，无周期相位），再拼接 274 维特权观测，共 539 维；PPO Critic 只用 274 维特权观测。特权信息包括 187 点地形高度、机身速度、接触、目标向量、六桩状态及当前二维路标。
- **Student**：在原尺寸赛道上执行自己的动作，冻结的 Teacher 根据同一时刻的状态给出动作标签，Student 用动作误差在线蒸馏；不另做 PPO。输入只有 `obs[1,265]` 和 `depth[1,4,48,64]`，不会读取高度扫描、路标或踩桩状态。CNN 编码深度，和本体特征合并，输出 `actions[1,16]`。训练动作采样标准差固定 0.05，ONNX 使用确定性动作。
- **相机与控制**：相机装在机身前部 [0.24, 0, 0.04] m，向下倾斜 50°，垂直视场 70°，每帧 64×48；无效深度按最远处理，有效深度裁剪至 0.05–3 m 后除以 3；四帧按最新到最旧排列，对应 0/80/160/240 ms，启动时用首帧补齐。MuJoCo 渲染近裁面按场景 extent 换算为实际 2 cm，随后仍按 0.05–3 m 裁剪并归一化。控制周期 20 ms；腿 Kp/Kd=80/2、动作尺度0.35，轮速尺度30、阻尼2。当前仍未完成 D435i 实机匹配。

### 7.2 过桩奖励、成功和失败

RC27 Teacher 保留基础姿态、限位、接触、轮速等奖励，用以下路径奖励引导过桩。训练命令仍是前向 0.15–0.35 m/s，横移和转向命令均为 0；中途会朝落脚路标调整身体，这不等同于会跟踪外部转向指令。

| 项 | 权重 | 判定 |
| --- | --- | --- |
| `parkour_goal_velocity` | +1.5 | 速度在当前路标方向上的投影除以前进命令，截到 [-1,1]；完赛后改为跟踪机身前向速度。 |
| `parkour_goal_yaw` | +0.5 | 完赛前奖励朝向当前路标，限制目标朝向的前向分量，避免车身略过路标后要求掉头。 |
| `stone_touch` | 每桩 +0.25 | 按左一→右一→左二→右二→左三→右三推进，由目标同侧前轮领踩；需要轮心投影在当级有效桩面内、轮底接近台顶且轮子有接触。路标只是引导，不代替踩桩判定。 |
| `stones_finish` | 一次 +2 | 六桩全部有效确认后，四轮同时接触出口台面且机身直立，立即锁存成功；不额外等待 0.2 s。 |

起步 0.75 s 宽限后，完赛前踩低地会终止；越界、跌倒和超时也结束回合。接触判定结合高度与平面范围，尚未按具体接触 geom 识别桩顶。完整过桩与单桩奖金均为实际一次性贡献。

### 7.3 Teacher 的两套课程

1. **台面五级**：所有级别保持原来的侧向位置、20 cm 宽、10 cm 高和远侧边缘，只往来路方向加长。其余五桩长 50 / 42.5 / 35 / 27.5 / 20 cm；左一从 30 cm 逐级缩到 20 cm，避免侵入出发台。前四级依次要求踩到第 2 / 3 / 4 / 5 桩，最终级要求六桩加出口。连续两局达标升一级，连续三局不达标降一级。
2. **辅助起始姿态**：开始约一半回合让左前轮已在左一、另外三轮留在入口台，用 IK 姿态练习难点“迈右一”。左一只预置进度，不补发奖励。原尺寸的辅助回合积累至少 256 局后，按右一成功率 EMA 从 50% 到 80% 将辅助比例从 50% 逐渐降至零，只降不升。正式成功率 `standard_completion` 只统计原尺寸、正常起点；同时看 `rc_terrain_fraction` 和 `assisted_right_one_ema`，以免把辅助回合的进展当作正式完赛。

Student 及正式评估使用标准起点、六桩原始尺寸和固定桩位，无辅助起点和台面扩大。比赛障碍为两排各三桩，单桩 20×20 cm、高 10 cm，两排中心相距 40 cm，同排前后间距 60 cm、两排前后错开 30 cm；入口和出口台各 80×80 cm。

### 7.4 RC27 比赛 GUI 与模型接管

[RC27 模型映射](sim2sim/dog27/rc_27/config/dog27.yaml)的 `6` 号指向
[四帧 Student ONNX](artifacts/dog27_rc_stones_student_history4/policy.onnx)。
启动 `python sim2sim/dog27/rc_27/sim2sim.py`，先用 `1` 号地形模型在入口用 W/S 和 Q/E 对准、停稳，
再按 `6`（也可用网页下拉框）。只重新初始化策略历史，保留机器人姿态、位置和速度；视觉策略接管后自动持续收到 `[0.25, 0, 0]`，无需再按 W。GUI 显示策略实际使用的最新深度帧（近亮远暗）。过桩后手动按 `1` 切回地形模型，切换时清空速度指令；现有 GUI 不会根据出口自动换回或自动刹停。

在 RC27 地图上已用实际 ONNX 验证槽位接管、前进指令和网页深度帧输出。正式评价应分别记六桩有效接触及出口完赛；仅看到机身越过桩区不能替代完赛统计。

### 7.9 独立沟壑：Dog27-Gap-Teacher

这是单独的 PPO Teacher 任务，当前没有 Student 或视觉部署。训练约 80% 沟壑、20% 平地，
沟深暂定 50 cm，沟宽依次为 **10–80 cm，每级 5 cm**，两岸同高。
Actor 用 265 维本体历史加 268 维特权观测；特权包括基础高度扫描和新增的两侧沟沿相对向量及沟宽（5维）。
机器人动作、控制参数和动力学随机化沿用普通地形任务。

速度指令为机身坐标系 `vx [-0.45,0.75]`、`vy [-0.30,0.30]` m/s、`yaw [-0.8,0.8]` rad/s。
训练约 25% 为零指令，其他包括纯前后、纯横移、纯转向、组合指令和偏采样的直行练习。
保留线速度和角速度跟踪；近零指令额外压轮速（-0.04）、腿速（-0.02）和机身漂移（-1），
不在跨沟时覆盖操作者指令。落到对岸且四轮在岸面支撑、机身直立持续三步后，每回合一次 +2。
成功后 0.3 秒轻惩罚竖直速度和横滚/俯仰角速度（权重 -1，两部分分别封顶），不影响前进指令。
掉进沟底终止。课程只评估成功跨沟、确实尝试跨沟未成功或掉沟，原地停和普通移动不会因此扣级；
两次成功升一级，三次失败降一级，80 cm 封顶。

本地训练示例：`PYTHONPATH=. python scripts/train.py Dog27-Gap-Teacher --env.scene.num-envs 4096`。
评估：`PYTHONPATH=. python scripts/play.py Dog27-Gap-Teacher --checkpoint-file /path/to/model.pt --num-envs 1 --viewer viser`。
Teacher 的 play 配置固定 80 cm；键盘 GUI 默认用旧权重测 60 cm，可通过 `--width-cm 80` 测 80 cm。联合 Student 仍按 60 cm 范围。

### 7.10 独立高台：Dog27-Platform-Teacher

单个垂直台沿接高平台，无斜坡或中间台阶。沿用沟壑 Teacher 的手动速度采样、基础动力学随机化与控制参数；训练约 60% 台下起步登台、25% 台上起步下台、15% 平地。
上下台分别统计课程，高度 **10–100 cm，每级 5 cm**。Actor 本体历史 265 维加特权 266 维；特权在基础高度扫描上新增台沿相对方向和台面高度，共 3 维。高台专用扫描将 187 条向下射线的起点抬高 0.90 m，只扫地形组；高程仍以 base_link 为参考，间距、量程和归一化不变。暂不加相机或 Student。

收到朝向平台的移动指令、距台沿约 18 cm 内且至少一只后轮撑着低地时，机身和前轮共同抬升的新进度累计最多 +0.4（20 cm 及以下关闭，20–50 cm 线性启用）、两前轮首次获得台面支撑 +0.6；随后后轮抬高的新进度累计最多 +0.5、两后轮首次获得台面支撑 +0.75；四轮各自确认台面接触后，全部留在台沿内侧、未掉下台面且机身直立 0.10 秒 +2；允许短暂抬轮，不再用竖直速度作成功门槛。用轮子接触、位置和轮底高度联合判断台面支撑。机身碰撞按原有规则处理。两次登台成功升级、三次有效失败降级；不尝试登台的回合不影响课程。

下台从台上距边约 1 m 的位置面向低地起步，仍要给移动指令。约 40% 的专门下台回合先停 0.8–1.4 秒再直走。前轮越沿和下探的新进度累计最多 +0.45，按四轮落到低地的新进度累计最多 +0.60。四轮在低地支撑且机身直立持续 0.10 秒给 +2；下台成功前已有轮子落地时，软罚过大的竖直速度、横滚和俯仰角速度。
下台两次成功升一级、三次有效失败降一级，和上台各自统计。障碍地形约 85% 的回合持续给 0.35–0.65 m/s 前进指令直到回合结束；只有这些专门回合参与升降级。其余障碍回合和全部平地回合练手动接管，继续采样零指令、纯转向和纯横移，两方向都采样。零指令的轮腿目标由策略输出，不覆盖轮速目标。零指令静止采用通用地形基础奖励。纯转向额外惩罚转速误差和前后/横向漂移；纯横移额外惩罚横速误差、前后漂移和偏航。
键盘 GUI 用 `--descent --height-cm 100` 测台上起步，用 `--height-cm 100` 测上台；旧权重需用 `--checkpoint` 换成新训练权重才能评估新增能力。

训练：`PYTHONPATH=. python scripts/train.py Dog27-Platform-Teacher --env.scene.num-envs 4096`。从已验证的 80 cm Teacher 权重续训时可设置 `DOG27_PLATFORM_WARM_CURRICULUM=1`，上台从 60/70/80 cm 混合起步，下台仍从 10 cm 起步；从零训练不要设置此变量。

### 7.11 沟壑与高台共用视觉 Student

任务 `Dog27-Gap-Platform-Student` 用一个 CNN 策略在线蒸馏两份冻结 Teacher。
环境约 40% 沟壑（10–60 cm）、40% 高台（10–80 cm）、20% 平地，训练启动时覆盖整个难度范围。
沟壑与平地由 Gap Teacher 提供确定性动作，高台由 Platform Teacher 提供；训练端按地形分配标签，
不把障碍类型、台高、沟宽或特权扫描直接传给 Student。两份 Teacher 保持各自的 533/531 维输入和原扫描方式。
Student 输入为无相位本体历史 265 维（含三轴速度指令）及四帧深度 `[1,4,48,64]`，
历史取 0/80/160/240 ms；固定采样动作标准差 0.05，推理取动作均值。模型继续接收前后、横移、转向和零指令，
但蒸馏不会自动补齐 Teacher 本来就不擅长的动作，需单独验证零指令和左右横移。

共用相机位置 [0.24, 0, 0.10] m、俯角 25°、垂直视场 90°，兼顾低地沟沿与前方高台上沿；
保留 5 mm 深度噪声和 1% 像素置远。这是一套待验证实机适配的仿真相机配置。
导出的 ONNX 使用独立协议 `dog27_gap_platform_depth_v1`，不会被 RC27 误当成梅花桩模型。

初始训练示例（并行数先按显存实测）：

```bash
DOG27_GAP_TEACHER=artifacts/dog27_gap_teacher/60cm_recovery/model_3100.pt \
DOG27_PLATFORM_TEACHER=artifacts/dog27_platform_teacher/raised_scan/model_4200.pt \
PYTHONPATH=. python scripts/train.py Dog27-Gap-Platform-Student --env.scene.num-envs 128
```

## 8. 域随机化与观测噪声汇总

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
| 视觉随机化 | 仅梅花桩使用 | 深度5mm噪声、1%像素置远；RC27固定桩位 |

基础Actor观测加性均匀噪声：角速度±0.2、重力方向±0.05、腿角±0.01rad、腿速±1.5rad/s、轮速±1rad/s。
命令和上次动作不加此类噪声。Critic不加这些观测噪声。
启动随机化、重置随机化、间隔推扰是不同机制：启动项不会默认每回合重新采样。

## 9. PPO、运行命令与断点注意事项

共同PPO骨干：ELU、观测归一化、MLP512/256/128（视觉Actor额外CNN）；每轮24步，每5个epoch、4个minibatch，
学习率5e−4、自适应KL调度，clip0.2、gamma0.99、lambda0.95、entropy0.005、desired_KL0.01，value_loss_coef1。
普通max_grad_norm0.5，跳跃1.0。所有任务每100轮保存；普通初始动作std0.6，跳跃/梅花桩Teacher 0.4，窄轮距继承桥任务0.25。

| 任务 | 默认最大轮数 | 默认实验目录 |
| --- | --- | --- |
| Dog27-Rough-Blind | 10001 | `logs/rsl_rl/dog27_blind_velocity/` |
| Dog27-Flat-Posture | 10001 | `logs/rsl_rl/dog27_flat_posture/` |
| Dog27-RunJump | 40000 | `logs/rsl_rl/dog27_standing_jump_distance/` |
| Dog27-Narrow-Velocity | 20000 | `logs/rsl_rl/dog27_narrow_velocity/` |
| Dog27-High-Wall | 10001 | `logs/rsl_rl/dog27_high_wall/` |
| Dog27-RC27-Stones-Teacher | 10001 | `logs/rsl_rl/dog27_rc_stones_teacher/` |
| Dog27-RC27-Stones-Student | 10001 | `logs/rsl_rl/dog27_rc_stones_student/` |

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

## 10. 历史任务、已移除项与当前未完成适配

- `Dog27-Flat-Blind`：基础平地/调试配置，保留相位，Actor275；它是若干任务的配置父类，不代表当前特殊地形仍有相位。
- `Dog27-Narrow-Bridge`：历史桥路线任务，Actor265、Critic268，含桥相对几何5维；现行训练意图由Narrow-Velocity替代。
  旧任务仍注册以兼容历史，不能把其推进/登桥奖金写入当前Narrow-Velocity奖励表。
- 通用地形旧ONNX275维（B＋相位）与当前265维模型需分清；现有模型不会随着源码修改自动改变。
- stair_lane/stair_lane20以及它们的强制直行、中心对齐、停滞/登顶奖励，不在当前通用任务配置中。
- 通用地形额外yaw_rate_error已随基线恢复移除；跳跃专用heading/yaw成本仍存在，两者不是同一项。
- 姿态任务已去掉的零指令额外动作变化/轮速目标惩罚，不等于跳跃自己的zero_command_wheel_action也被删除。
- 视觉任务当前相机为通用深度模型，D435i模式内参、帧率、延迟、真实安装外参尚待按硬件校准，不应直接当成已完成sim2real。
- RC27 当前已支持四帧视觉 Student 热切换。单模型的零指令站稳、倒车、转向与完赛自动停尚未训练或接入；入口对准和出口接管使用地形模型。

## 11. 关键源文件导航与核对方式

- [任务注册](src/tasks/velocity/config/dog27/__init__.py)、[跳跃注册](src/tasks/jump/config/dog27/__init__.py)
- [共同基础环境](src/tasks/velocity/velocity_env_cfg.py)、[Dog27基础覆盖](src/tasks/velocity/config/dog27/env_cfgs.py)
- [基础轮腿奖励](src/tasks/velocity/config/yqz_000/mdp/wheel_rewards.py)、[TPin3核](src/tasks/jump/mdp/tpin3_kernels.py)
- [普通课程v2](src/tasks/velocity/config/dog27/mdp/performance_curriculum.py)、[分地形统计](src/tasks/velocity/config/dog27/mdp/terrain_diagnostics.py)
- [高墙几何和逐轮判定](src/tasks/velocity/config/dog27/mdp/stair_lane.py)、[独立高墙课程](src/tasks/velocity/config/dog27/mdp/high_wall.py)
- [窄轮距](src/tasks/velocity/config/dog27/mdp/narrow_velocity.py)、[轮胎包络](src/tasks/velocity/config/dog27/mdp/narrow_bridge.py)
- [姿态命令/奖励](src/tasks/velocity/config/dog27/mdp/posture.py)、[跳跃命令](src/tasks/jump/mdp/commands.py)
- [视觉地形/图像/奖励](src/tasks/velocity/config/dog27/mdp/stones_vision.py)、[视觉导出](src/tasks/velocity/config/dog27/stones_runner.py)

核对一项奖励，应先加载最终任务配置，检查 `cfg.rewards`，再看其func和params，不要只看父类或README历史描述。
核对观测，应同时检查任务项顺序、history_length、噪声/scale、ONNX输入列表、参考角和动作尺度。
课程最大等级只表示当前某些环境正在训练该难度，不是整个模型已稳定通过；累计成功率混合不同高度，也不是固定障碍独立测试成功率。

## 附录：本次文档核对的配置指纹

以下是任务入口和关键实现的SHA-256前12位，便于判断后续源码是否已变化。

| 文件 | SHA-256前12位 |
| --- | --- |
| `src/tasks/velocity/config/dog27/env_cfgs.py` | 6734a3718cdf |
| `src/tasks/velocity/config/dog27/posture_env_cfg.py` | ab1c2bdd9361 |
| `src/tasks/jump/config/dog27/env_cfg.py` | a13f7de15c5e |
| `src/tasks/velocity/config/dog27/narrow_velocity_env_cfg.py` | 9170beee8f5b |
| `src/tasks/velocity/config/dog27/high_wall_env_cfg.py` | 6ffadbe4f18b |
| `src/tasks/velocity/config/dog27/stones_env_cfg.py` | b45eb0e7c45c |
| `src/tasks/velocity/config/dog27/mdp/performance_curriculum.py` | 1aab1bd0a60b |
| `src/tasks/velocity/config/dog27/mdp/stones_vision.py` | 117d8aeb8a83 |
