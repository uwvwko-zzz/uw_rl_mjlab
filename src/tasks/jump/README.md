# Dog27-RunJump · 立定跳远 v3

保留平地站立、零指令静止和基础移动，新增真实高度/距离条件的立定跳远。

- Actor仍是55维×5帧=275维，普通MLP＋PPO，不用GenHis；距离维度现在参与训练。
- 请求时锁存位置和朝向，首次落地时冻结距离；落地后的滚动不计入。
- 成功同时要求高度、距离、首次触地姿态合格，且固定0.3s缓冲观察中无反弹或摔倒。缓冲动作不重置计时，恢复速度和四轮同时接地不作为成功硬门槛；零命令制动和静止奖励保留。
- 距离不会换算成普通移动命令。零移动命令下轮目标0，REQUEST同样制动；落地恢复正常站姿，有用户移动命令才继续移动。
- 保留Dog27腿80/2、动作尺度0.6、轮尺度30、阻尼2及真实电机与关节限制。
- 保留随机化，以及起跳超时接地和腾空四腿高度差惩罚。
- 奖励修订`standing_distance_balanced_v4_yaw`：前向速度连续得分与横向Huber惩罚分开，首次落点误差按固定10cm尺度扣分，降低纯高度/腾空收益；未落地就失败同样结算缺失距离成本。

- 高度评分维持5cm尺度，保留首次落地最高高度Huber成本与首次离地向上速度奖励，按整次实测回报平衡权重。

[完整奖励、成功阈值及训练说明](../../../docs/dog27_standing_jump_distance.md)

```bash
python -m scripts.train Dog27-RunJump \
  --env.scene.num-envs 8192 --agent.max-iterations 40000 \
  --agent.run-name standing_jump_distance_v3
python scripts/dog_27/export_jump_onnx.py /path/to/model_1000.pt
python sim2sim/dog27/jump_sim2sim.py --onnx /path/to/policy_1000.onnx --height .7 --distance .36
python scripts/dog_27/eval_jump.py /path/to/model_1000.pt --distance 0 .15 .36 --velocity 0
```

新协议`dog27_standing_jump_distance_v3`，需重新训练。旧的v1/v2和普通275维权重拒载。日志目录`logs/rsl_rl/dog27_standing_jump_distance/`，每100轮保存PT/ONNX。短程功能测试模型不能用于判断训练是否收敛。

请求瞬间实际速度仅记录，不作为成功硬门槛；停车准备、轮制动及零指令静止奖励保留。

跳跃高度指令上限1m（机身相对地面的最高高度），距离上限1.2m，GUI滑条及请求校验同步支持；旧模型可测试新指令，但不代表已训练到该范围。

跳跃起跳、首次腾空和首次触地增加相对请求朝向的偏航角惩罚（-4，10°尺度）及yaw角速度惩罚（-1，0.5rad/s尺度），普通移动转向不增加这两项成本。

距离课程追加120cm级，完整课程为15/25/40/60/80/100/120cm；高度上限保持100cm，旧课程检查点可继续加载。
