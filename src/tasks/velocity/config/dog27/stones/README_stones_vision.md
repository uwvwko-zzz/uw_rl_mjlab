# Dog27-Stepping-Stones-Vision

独立视觉梅花桩任务。当前已实现训练框架、CNN策略导出与原生MuJoCo GUI演示，尚未上传服务器。

## 地形与课程

尺寸取自本地 `sim2sim/dog27/maps/obstacle_course_2027.xml`：两排各3个方桩，
最终桩面20×20cm，高10cm，两排中心间距40cm，同排前后间距60cm，两排前后错开30cm。
入口和出口平台均80×80cm。桩间保留真实低地碰撞；踩低地或越过路线边界会失败，不能绕行。

8级课程把桩面从50cm缩到20cm、高度从2cm升至10cm，间距保持比赛尺寸。
训练有4组布局，每级各桩位置随机扰动±2.5cm；奖励使用与实际几何一致的桩心元数据，
这些元数据不进入Actor。play使用无扰动的比赛尺寸。
有效踩到全部6个桩后，四轮在出口台面触地且机身直立即锁存成功，不清零速度指令。
两次成功升一级，三次有效失败降一级，最高级保持。出生点在入口平台。

## 相机与观测

相机固定在base_link前部，位置(0.24,0,0.04)m，朝前并向下50°，垂直FOV70°。
使用真实渲染深度图64×48，近端0.05m、截断距离3m。
非正或非有限深度按最远处理，裁剪后除以3，NCHW格式。
训练深度加5mm标准差噪声、1%像素置为最远值，play关闭图像噪声。

Actor：原有无相位本体53维×5帧=265维，另加单帧深度图(1,48,64)。
深度分支使用三层CNN(16/32/32通道)，与本体特征合并再输出16维动作。
Actor没有桩坐标、目标位置或高度扫描。Critic为原263维加目标相对向量3维、已踩桩标记6维，共272维，
保留187点高度扫描。图像不堆5帧；本体历史保留5帧。

腿Kp/Kd=80/2、动作尺度0.35、轮速尺度±30、轮控制阻尼2，保持地形任务参数。
踩桩按赛道前进方向依次确认，左桩由左前轮领踩，右桩由右前轮领踩。接近奖励只看当前目标桩和指定前轮，并按其余轮子的支撑情况缩放。
保留基础移动奖励和域随机化。每个桩首次有效触地奖励+0.25，每回合最多6次；
完整通过奖励+2，每回合一次。这些是抵消管理器dt缩放后的实际贡献。
不奖励在低地行驶；站在入口不算完成。通过后命令置零。

## 训练与部署

默认128并行；视觉渲染和CNN开销与盲模型不同，扩并行前先测显存及每秒环境步数。

```bash
PYTHONPATH=. python scripts/train.py Dog27-Stepping-Stones-Vision \
  --env.scene.num-envs 128 --agent.resume False
```

实验目录 `logs/rsl_rl/dog27_stones_vision/`，保存PT时自动导出双输入ONNX，写入相机、深度处理
和checkpoint元数据。输入为 `obs[1,265]`、`depth[1,1,48,64]`，输出 `actions[1,16]`。
这不是单输入盲模型，普通sim2sim和RC27选择器会提示使用专用脚本。

```bash
python sim2sim/dog27/stones/stones_sim2sim.py --onnx /path/to/vision_policy.onnx
```

原生GUI：W/S调整前后指令，A/D侧移，Q/E转向，X归零，R重置，空格暂停。
初始命令为零；左下角显示同一前置相机的深度图。
`--difficulty 0..1`选择演示难度，默认1为比赛尺寸；无界面验证可加
`--headless --duration 10 --vx 0.2`。

验证记录位于 `artifacts/dog27_stones_vision/`，包含相机画面、PT/ONNX数值对比。
短程训练及导出验证只证明管线可运行，不代表已经学会过桩。

## RC27 固定赛道：Parkour Teacher → 视觉 Student

Teacher 正式评估与 Student 使用 RC27 梅花桩原尺寸和位置（六桩 20×20 cm、高 10 cm、错列，
同尺寸的出发台和出口台），只提取该障碍，不引入赛场上的其他障碍。
正式评估不放大桩面、不改变间距、不加地形位置扰动。

- Teacher：PPO，输入本体历史和特权观测（高程扫描、当前路径目标、踩桩状态等），不开深度相机。
- Student：RSL-RL 在线蒸馏。Student 在相同赛道上执行动作，
  冻结的 Teacher 读取同一状态给动作标签；Student 最小化动作误差，部署只使用本体和 50° 深度。
- Parkour 奖励：沿当前目标方向的速度投影（1.5）和朝向跟踪（0.5）。
  当前目标按左一、右一、左二、右二、左三、右三推进；目标位置根据领踩前轮的标称偏移换算成机身路标。
  路标只做引导，仍须按序确认六桩，再由四轮在出口台面触地判成功。
  先验证 Teacher 能稳定完赛，再用其 checkpoint 蒸馏，Student 才有可学习的动作。

```bash
PYTHONPATH=. python scripts/train.py Dog27-RC27-Stones-Teacher --env.scene.num-envs 4096
DOG27_RC_STONES_TEACHER=/absolute/path/model_XXXX.pt \
  PYTHONPATH=. python scripts/train.py Dog27-RC27-Stones-Student --env.scene.num-envs 256
python sim2sim/dog27/stones/stones_sim2sim.py --onnx /path/to/student/policy.onnx --difficulty 1
```

Teacher 权重必须来自该任务。Student 可用训练脚本的常规 resume 选项恢复自己的 checkpoint。

移植边界：原版 Parkour 的目标到达半径、地形课程、绊脚/踩边惩罚与深度时序编码
没有原样迁入。此版本采用 RC27 按序接触判定与同一套 RC 桩位；Student 为单帧深度 CNN。
触桩目前仍用地形接触、轮心投影和轮底高度联合估计，未按接触到的具体 geom
区分桩顶和桩侧。学成前应检查逐轮落点、越界率以及 6/6 完赛率。

Teacher 起始状态课程：初始约 50% 回合从正常出发台起步，另约 50% 从
左前轮在左一、其他三轮在出发台的 IK 姿势开始。辅助回合的首桩预置为已踩但
不发首桩奖励。辅助右一成功的指数滑动平均在收集至少 256 个辅助回合后，
从 50% 到 80% 时将辅助起始比例从 50% 逐步降到 0%；比例只降不升。
看 `Curriculum/start_state/assisted_right_one_ema` 和 `standard_completion`
区分练习进展与正式完赛。Student 和 Teacher 的 play 配置继续用标准起点。

Teacher 训练还使用五级台面课程。六桩保持 RC 宽 20 cm、高 10 cm、原侧向位置和
原远侧边缘，只朝来路加长。左一的长度从 30 cm 逐级收至 20 cm，避免越过出发台；
其余五桩按 50 / 42.5 / 35 / 27.5 / 20 cm 递减。训练的接触判定使用当级实际台面范围。
各环境在前四级分别以按序到达第 2 / 3 / 4 / 5 桩为升级目标，连续两局达标升一级；
未达该级目标连续三局降一级（最终级以完整过关为目标）。
辅助起点的减量只看原尺寸回合的右一表现，正式成功率只统计原尺寸、正常起点的回合。

RC27 Student 的当前视觉配置使用 4 帧深度，时间偏移为 0/80/160/240 ms，按从新到旧
输入 `[1,4,48,64]`。每回合首帧用来填满历史，Sim2Sim 读 ONNX 的深度历史元数据，
兼容旧的单帧模型。Student 采样动作的标准差固定为 0.05，确定性推理仍输出动作均值。
用 `DOG27_RC_STONES_STUDENT_WARMSTART=/path/to/old_student.pt` 可从单帧 Student
续训。旧卷积复制到最新帧通道，其他通道初始为零，保留其余模型权重和归一化状态，
重新初始化优化器；若未另设 Teacher 路径，就用旧存档里冻结的 Teacher。
