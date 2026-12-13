# TPOUT 接入

使用原始 `urdf/tpout_native.urdf`，保留关节轴、质量、惯性、碰撞形状。转换模型为 `xmls/tpout.xml`。轮关节原限位 ±9999 视为连续旋转。

默认物理站姿与 Go2W 相同，原始坐标角度为：{'FR_hip_joint': -0.1, 'FR_thigh_joint': 0.9, 'FR_calf_joint': 1.8, 'FR_foot_joint': 0.0, 'FL_hip_joint': 0.1, 'FL_thigh_joint': -0.9, 'FL_calf_joint': -1.8, 'FL_foot_joint': 0.0, 'RR_hip_joint': 0.1, 'RR_thigh_joint': 0.9, 'RR_calf_joint': 1.8, 'RR_foot_joint': 0.0, 'RL_hip_joint': -0.1, 'RL_thigh_joint': -0.9, 'RL_calf_joint': -1.8, 'RL_foot_joint': 0.0}。初始高度 0.490166 m，默认姿态轮心间距 0.502535 m，轮半径 0.0988581266 m。

当前训练任务为 `TPOUT-Descent-Curriculum-Blind`。轮关节方向映射 FR/FL/RR/RL 为 +1/-1/+1/-1。

全部腿关节 PD 为 Kp=80、Kd=2，力矩上限按 URDF 为 180 Nm；轮速度控制增益 1.5，力矩上限 28.68 Nm。这些 PD 值需要实测或训练验证。

```bash
python scripts/train.py TPOUT-Descent-Curriculum-Blind --env.scene.num-envs 4096
python sim2sim/tpout/sim2sim.py --policy logs/tpout/descent_curriculum_10000/policy_10000.onnx
```

已下载的 TPOUT 模型及训练记录位于 `logs/tpout/`。运行环境和入口见 `sim2sim/tpout/README.md`。Go2W 策略不应直接当作 TPOUT 策略使用。
