# 导航执行接口

当前实现：`navigation/execution.py`，仓库入口：`scripts/run_nav2_warehouse.py`。
ROS 2 Humble / Nav2 NavigateToPose，仿真与节点需使用相同 ROS_DOMAIN_ID。

## Python 调用

`NavigationExecution(action_client, goal_factory, emit, stop)` 不创建节点、不推进仿真。
调用者持续 spin ROS 节点，并调用 `update(sim_time, pose, localization_valid)`。

- `submit(x, y, frame_id, sim_time, pose, timeout_s=180, yaw=0)`：返回 task_id；单任务执行，禁止覆盖活跃任务。
- `snapshot()`：查询当前任务状态、原因、目标、位姿、运行时间、反馈剩余距离、Nav2 原始状态。
- `cancel(reason="USER_REQUEST")`：发起取消；返回是否受理，取消是异步的。
- `update(...)`：推进状态检查，返回状态快照。pose 为目标坐标系下的 `(x,y,yaw)`，yaw 为弧度。
- `events` / `trajectory`：本任务事件和带仿真时间的位姿采样。

`goal_factory(x,y,yaw,frame)` 返回 NavigateToPose.Goal。`emit(dict)` 接收事件。
`stop()` 必须锁止速度输入，避免旧目标继续发指令。调用新任务前，宿主确认旧动作已结束并显式重新启用底盘。
当前仓库脚本每次运行一个目标；复用执行器可连续提交任务。

## ROS 接口

| 接口 | 类型 | 用途 |
| --- | --- | --- |
| `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Nav2 目标和反馈；由执行器封装 |
| `/navigation/status` | `std_msgs/msg/String` | JSON 状态，约每仿真秒一次，状态转换立即发布 |
| `/task/events` | `std_msgs/msg/String` | 同一事件流，含 task_id 和仿真时间 |
| `/navigation/get_status` | `std_srvs/srv/Trigger` | message 返回当前 JSON 状态 |
| `/navigation/cancel` | `std_srvs/srv/Trigger` | 请求取消当前目标；success 表示受理，不表示已经停止 |

话题使用 reliable、volatile、depth=10；晚加入的消费者通过 get_status 取得快照。
服务随仓库进程存在，退出后用持久化 JSON 查询结果。不要直接向 Nav2 提交竞争目标。

```bash
# 在已 source ROS2 的另一终端中运行
ros2 service call /navigation/get_status std_srvs/srv/Trigger '{}'
ros2 service call /navigation/cancel std_srvs/srv/Trigger '{}'
ros2 topic echo /task/events
```

## 状态与依据

执行中：`SUBMITTING → EXECUTING → CANCELING`（需要取消时）。终态：

| 状态 | 判定依据 |
| --- | --- |
| SUCCEEDED | Nav2 返回 status=4，接近目标本身不会触发成功 |
| CANCELED | 用户请求取消，或 Nav2 返回 status=5 |
| TIMEOUT | 目标执行达到仿真时间上限，或接受目标等待超过 20 秒墙钟时间 |
| BLOCKED | 接受目标后，默认连续 30 仿真秒未相对位置锚点移动至少 0.1m |
| LOCALIZATION_LOST | 位姿非有限值或目标坐标系到 base_link 的 TF 不可用/过期 |
| FAILED | Nav2 拒绝/中止、通信异常或启动失败；保留具体 reason |

BLOCKED 的 reason 是 `NO_POSITION_PROGRESS`：表示持续位置停滞，**不能证明物理通道堵死**。
绕行只要有位置移动就算进展，不以到目标的直线距离是否下降判断。
长时间原地旋转也会触发这一判据；可使用 `--no-progress-timeout` 调整。

仓库定位检查查询最新可用的 TF，动态变换时间戳相对推进时间不得超过 2 秒。
监测不要求恰好在 now() 查到变换，避免把正常传输延迟误判为定位丢失；
每个仿真步消费多个就绪回调，避免 clock、TF、action 和服务共用节点时积压。
当前仍为轮式里程计 + 静态 map→odom；此检查能发现数据失效，不能发现长期定位漂移或 AMCL 粒子退化。
终态保存原始 `nav2_status`，超时/停滞/定位失效触发取消时，保留触发原因，不被取消结果覆盖。
取消最多等待 5 秒墙钟时间；未确认时标记 `cancel_unconfirmed=true`，锁止速度且禁止复用执行器提交新任务。

## 运行与产物

```bash
~/isaacsim/python.sh scripts/run_nav2_warehouse.py --tag interface_run
# 无录像时可仅用激光无头运行
~/isaacsim/python.sh scripts/run_nav2_warehouse.py --headless --cancel-after 3 --tag cancel_check
```

`outputs/runs/navigation/<tag>.json` 保留旧字段，增加 `execution`、`events`、
`trajectory_samples`、`goal_frame`；`<tag>_events.jsonl` 在执行中逐条刷新。
`status_name` 是统一状态，`status` 保留 Nav2 数值。启动失败也生成 FAILED 记录。
`trajectory_samples` 每项为 `[sim_time,x,y,yaw_rad]`。
`min_obstacle_dist_m` 沿用旧语义，为机器人位置到障碍物中心的距离，不是表面间隙。

所有正常退出、提前返回和 Python 异常路径通过 ExitStack 清理本次启动的进程组、录像、节点和仿真。
SIGINT/SIGTERM 在任务执行阶段转为取消请求。SIGKILL/解释器崩溃无法执行 Python 清理。
启动时发现同 ROS 域已有导航进程会报错，避免误杀其他任务；可使用独立 ROS_DOMAIN_ID。

## 故障注入验收

以下开关默认关闭，仅用于接口验收，不会直接设置执行器终态：

```bash
# 接受目标 3 秒后锁止驱动；以 8 秒监测窗口加速验证无进展判据
~/isaacsim/python.sh scripts/run_nav2_warehouse.py --headless --no-obstacles \
    --test-fault immobilize --no-progress-timeout 8 --tag interface_blocked_check

# 接受目标 3 秒后停止发布 odom→base_link，其他数据继续发布
~/isaacsim/python.sh scripts/run_nav2_warehouse.py --headless --no-obstacles \
    --test-fault drop-odom-tf --tag interface_localization_check
```

`--fault-after` 指定接受目标后注入故障的仿真秒数，默认 3。
`test_fault` 记录实际触发时间、触发前速度与位姿；若未触发，不能把结果算作故障验收成功。
`immobilize` 验证持续位置停滞，不代表物理通道阻塞或规划器绕行能力。

节点通过持久注册的独立 SingleThreadedExecutor 消费 TF、clock、Action 和服务回调。
提交目标前锁止驱动，等待 TF 连续有效至少 0.5 仿真秒；10 秒墙钟仍未就绪则报告
`FAILED / RUNNER_ERROR`，error 包含 `TF_PREFLIGHT_TIMEOUT`。提交前的 IDLE 不等于定位丢失。

终态先锁止速度并停稳，再观察至少 1 秒仿真时间，记录 `stop_check`：
真值平移不超过 0.01m、偏航变化不超过 0.05rad，且速度入口锁止、最后指令为零才通过。
真值只用于此评测，不参与导航。终态不会因停车检查结果而改写，验收时需要同时检查 passed。
失败记录在 Kit 关闭前写入，避免关闭行为使结果丢失。


语义模式 `--semantic-color` 现已接入同一执行器，使用窗口模式同时采集 RGB-D 与 RTX 激光。
`/navigation/get_status` 额外包含 semantic_task；`/task/events` 另含 kind=semantic_task 的任务事件。
导航到达和视觉任务完成分开判定，见 [视觉目标导航闭环](视觉目标导航闭环.md)。
