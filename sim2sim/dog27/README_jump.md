# Dog27 立定跳远 GUI（v3）

```bash
/home/uwvwko/桌面/mjlab/.venv/bin/python sim2sim/dog27/jump_sim2sim.py \
  --onnx /path/to/new_distance_policy.onnx --height .70 --distance .36
```

默认GUI `http://127.0.0.1:8772`，仅平地。模型必须使用新协议`dog27_standing_jump_distance_v3`重新训练；旧的`policy_3100.onnx`等距离固定0模型不能用于新版。

- 高度、距离滑块直接设置策略命令，按J触发一次；修改距离本身不会触发。
- 距离0为原地跳，正值为沿请求时朝向的前向目标距离，范围0–0.6m。
- 起点是请求时位置，终点是首次落地位置；落地后的滚动不补距离。
- 不再将距离换算为普通前进速度；立定跳远依靠策略蹬腿产生冲量。
- W/S前后、Q/E转向控制普通移动；无移动指令时落地后轮目标0并恢复静止。
- 首次落地锁存目标误差和姿态；固定观察0.3s，无反弹或摔倒才结算成功。缓冲时无需持续静止，结算前不接受第二次跳跃。
- 保留控制参数：腿80/2、腿尺度0.6、轮尺度30、轮阻尼2。

默认模型路径为`sim2sim/dog27/model/standing_jump_distance_policy.onnx`，需导出新训练模型。RC27同样支持新版接口并保留1/2/3切换不重置位置和P低趴按键。

[奖励与成功标准](../../../docs/dog27_standing_jump_distance.md)

跳跃高度指令上限1m（机身相对地面的最高高度），距离上限1.2m，GUI滑条及请求校验同步支持；旧模型可测试新指令，但不代表已训练到该范围。
