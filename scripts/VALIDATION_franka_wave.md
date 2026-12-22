# Panda + Wave 验证记录

日期：2026-12-22（Asia/Shanghai）。

**当前结论：23:26启动已完成负载核对和短时静态FCI保持，用户确认两者稳定；逐轴键盘运动尚未验收。**
负载首帧读回误判与同步TCP查询阻塞反馈的问题已修复，并在第二轮实机启动中核对。
机械臂已响应F2进入inference；23:32会话又确认F2启用/暂停，并生成9个X方向目标。
逐轴单次位移、完整方向和故障联动仍未完成验收。
用户已确认两个定位孔对齐（未使用定位销），安装变换已填写。

| 项目 | 结果 | 证据与边界 |
|---|---|---|
| RT 内核 | 通过运行检查 | 当前 `5.15.0-1032-realtime`；`/sys/kernel/realtime=1` |
| 实时权限 | 通过 | 普通用户 rtprio=99、memlock=unlimited、FIFO 99 进程成功 |
| NVIDIA | 通过当前运行检查 | 两张 RTX A4000；驱动 580.196.07；RT DKMS 已安装，nvidia-smi 正常 |
| 网卡驱动 | 已加载 | eno1/e1000e；USB/ax88179_178a；Wi-Fi/rt2800usb。USB 在原内核使用 cdc_ncm |
| 持久网络配置 | 已保存 | Franka 主机 .150/24；Wave 主机 .240/24；均无 IPv4 默认网关，未改设备 IP |
| Panda 连通性 | 23:10 只读复查通过 | 用户激活 FCI 后，libfranka 0.9.0 成功连接；server version 5、idle、current_errors=[]；eno1 为1000 Mbps |
| Wave 连通性及身份 | 23:10 只读复查通过 | WAVE01B1R-001508，W01 右手，192.168.10.20，固件 3.0.10，22 关节反馈 |
| Wave 链路及告警 | 100 Mbps，仅链路速率警告 | 23:10无0x0501，当前返回0x0902（非千兆链路）；正确直连路由及反馈新鲜度通过 |
| 安装变换 | 已按用户确认及官方几何填写 | 原厂直装；两个定位孔对齐、未插销；F←model 为Rz(-pi/2)、零平移；确认依据已记录在配置 |
| Wave 初始姿态 | 23:26实机保持通过 | 按22关节实测姿态保持；297帧holding，最大关节误差约0.0000803 rad；用户确认手势稳定 |
| Desk 空末端 | 23:26启动通过 | m_ee=0；Wave作为独立load应用，m_load=1.309765 kg；没有重复配置末端质量 |
| 官方模型与负载聚合 | 无硬件测试通过 | 固定模型版本；总质量1.309765 kg；COM、坐标旋转、平行轴定理、手势变化、无效参数拒绝 |
| 负载应用及读回 | 23:26实机通过 | 质量、COM、惯量全部与计算值一致；遥测load_readbacks.matches=true，随后成功进入standby |
| Panda FK / 雅可比 | 无硬件测试及最新只读比较通过 | d7=0、法兰 z=.107；23:10 FK及雅可比最大误差均约1.11×10⁻¹⁶；数值差分测试通过 |
| 软件方向响应 | 通过 | DLS 的底座六轴正负输入均已检查；不能替代实机方向验收 |
| 真实方向响应、位移 | 已有X方向输入，尚未验收 | 23:32生成9个X目标，包含连续重复按键；不能将连续动作当成单次1 mm验收。其余轴仍待验证 |
| 暂停、重新启用 | 实机启用及暂停通过；恢复周期待测 | 23:32两次F2依次进入inference和standby；暂停后的a/d未生成目标；完整恢复周期待测 |
| Wave 保持与故障恢复 | 保持通过；实机恢复待测 | 23:26最大发布间隔20.67 ms、无反馈超时；用户确认手势稳定；实机故障恢复待测 |
| 故障联动 | 核心状态机测试通过，实机待测 | 实际 WaveInterlock 驱动实际 ArmControlSession；反馈截止时暂停，恢复须 F2 |
| 插件与 Zenoh | 集成测试通过 | 四个真实工厂加载；Wave/Cartesian/Keyboard 使用真实 loader、Zenoh 和 PTY；Franka I/O 未模拟为实机通过 |
| 退出及初始化失败清理 | 通过 | Ctrl-C 恢复终端；SIGTERM 退出；配置失败清理；键盘终端挂断使整个管线停止 |
| 原 Wave 遥操作 | 回归通过 | W01/W02 布局、跟踪丢失和重新获得等现有用例 |
| 记录与测量摘要 | 测试通过 | 真实 Zenoh 录制及 SIGTERM 刷盘；负载比对、法兰旋转、漂移/位移、故障观测分析 |

复现：`scripts/build_franka_wave.sh --test`，CTest 共五组：
`franka_wave_core`、`franka_wave_plugin_load`、`franka_wave_integration`、
`franka_wave_teleop_regression`、`franka_wave_monitor`。
安装确认后的五组测试曾全部通过（20.20秒）。负例改用独立未确认配置，继续检查
未确认安装和缺失证据会被拒绝；正例核对真实配置的定位孔方向、法向和贴合原点。
首轮故障修复后的五组测试全部通过（19.91秒），新增延迟读回、持续错误/非有限读回、取消，
以及后台TCP查询阻塞、校验期限、故障传播与停止的回归用例。
最新日志位于 `build/franka_wave/tests-readback-status-fixed.log`；系统报告位于
`build/franka_wave/realtime-running.json`，只读启动报告位于 `build/franka_wave/preflight.json`。
报告随复查更新，历史数值不能代替新的现场读回。

23:10只读预检 **READY、errors=[]**；归档为 `build/franka_wave/preflight-20261222T231031.json`。
报告包含实际使用的安装变换及确认依据。100 Mbps链路保留警告。
上述23:10报告早于首次实机启动，后续执行情况见下方故障记录。

12月22日安装照片、官方模型与用户确认：

- 已查看用户提供的正面和侧面安装照片；可以核对外观，贴合面内的定位销与定位孔不可见。
- 固定版本的 Wave `flange_B.STL` 中，安装贴合面为模型 z=0，中央定位凸台伸至 z=-2 mm；独立定位孔位于模型 −X 方向，孔中心距轴心约25 mm。腕部通过模型内部的0.5 mm固定变换连接，不能将整段腕部长度再加到安装变换中。
- Franka 官方 `franka_ros` 0.9.0 的 `link7.dae` 按其场景变换及 `joint8` 的107 mm偏移转换到法兰 F 后，独立定位孔位于 F 的 +Y 方向。可视网格用于核对方向，不将其约0.2 mm的表面离散偏差当成安装间隙。
- 用户先确认“没有使用定位销”，随后确认“确认两个定位孔对齐，只是没插销”。结合此前原厂法兰直装说明，采用 `F_R_model = Rz(-pi/2)`、平移为0。孔位对齐不等同于声称已安装定位销；配置证据中明确保留这一差别。
- 已将列主序变换 `[0,-1,0,0, 1,0,0,0, 0,0,1,0, 0,0,0,1]` 写入配置，设置 `mount.confirmed=true` 并记录证据。重新安装、松开调整或改变安装朝向后须重新核对。

原始依据：[Wave 固定版本模型与网格](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/8007f8aba499373bf6cae0e5c2d8fd10148cae36/wave_01/right_sharpa_wave)、[Sharpa 法兰图纸](https://github.com/sharpa-robotics/sharpa-opencad-library/blob/main/wave_01/adapter/Flange-Interface.pdf)、[Panda 官方 link7 网格](https://github.com/frankarobotics/franka_ros/blob/0.9.0/franka_description/meshes/visual/link7.dae)、[Panda 官方法兰固定变换](https://github.com/frankarobotics/franka_ros/blob/0.9.0/franka_description/robots/panda_arm.xacro)。下载和离线投影保存在 `build/franka_wave/mount-reference/`。

23:10实测手势的离线负载预览：

- 直接复用插件的 `WavePayloadModel` C++ 实现计算，未发送设备命令。
- 总质量：1.309765 kg；Panda法兰坐标系下质心约 `[0.008506630, -0.000740143, 0.089395986]` m。
- 关于总质心、表达于Panda法兰坐标轴的惯量矩阵（kg m²）：

```text
 0.003333877915   0.000110628605  -0.000009683183
 0.000110628605   0.004243637228   0.000039206888
-0.000009683183   0.000039206888   0.001459221508
```

三个主惯量均为正。完整手势、变换和计算结果位于 `build/franka_wave/payload-preview.yaml`，
其中明确记录 `load_applied: false`。此预览不是已经保持的手势；真实启动时重新采样并计算，
仅在Wave保持就绪后才应用并读回验证，不能直接把该预览当作控制柜已接收的负载。

23:13首轮启动故障与修复：

- 原始遥测：`build/franka_wave/session-20261222-231331-21170.jsonl`。机械臂1018帧均为
  `init`，没有进入控制会话；首轮终端明确报 `Wave setLoad readback mismatch`。
- 负载实际已应用：后续只读检查得到 `m_load=m_total=1.309765 kg`，COM与惯量与该会话
  计算值一致。原代码只核对 `setLoad()` 后第一帧UDP状态，现改为在FCI循环外等待最多1秒，
  持续读取新状态并发布遥测；全部参数匹配才允许控制。超时仍阻断并打印期望/实际值。
  23:24只读预检再次READY；与首轮会话计算值比较，质量、COM、惯量最大误差均为0，
  Panda为idle且current_errors=[]。证据：`build/franka_wave/readback-failure-diagnosis.json`，
  预检归档：`build/franka_wave/preflight-20261222T232404.json`。
- 原保持循环每100 ms同步读取控制源、控制模式和电机使能。五轮只读计时显示三次TCP查询
  合计通常约200–225 ms；实际会话发布间隔最大335.19 ms，超过300 ms反馈期限。
- 查询已移到独立线程，读取失败或控制源/模式/使能不符时撤销就绪。UDP反馈及FCI看门狗
  仍为300 ms。完整TCP校验结果期限为500 ms，覆盖实测偶发约357 ms的完整查询耗时；
  超过该期限仍阻断，不无限使用旧校验结果。
- 使用与插件相同的后台校验类进行只读实机采样，不改变控制源、不发送目标：5秒250次采样，
  249个不同反馈时间戳，最大循环间隔20.087 ms，最大数据年龄20.084 ms，22轮TCP查询完成。
  日志：`build/franka_wave/wave-async-status-probe-500ms.log`；计时基线：
  `build/franka_wave/wave-query-timing.log`。
- 新启动入口保存 `.console.log`，以便下一次完整启动保留全部错误。此处的只读测量证明
  采样循环不再被TCP查询阻塞，不能替代实机MIT保持与Franka控制会话的完整复测。

23:26第二轮实机启动：

- 原始记录 `build/franka_wave/session-20261222-232627-24711.jsonl`，计算摘要同名
  `.summary.json`，完整终端日志同名 `.console.log`。
- 23:26:41负载核对成功，进入standby。229帧standby覆盖约4.589秒，法兰位置相对起点
  最大变化0.09064 mm、旋转0.0008504 rad；最后估计外力约 `[0.738,0.321,1.649]` N，
  外力矩约 `[-0.00372,0.02984,0.26882]` N·m。该记录为短时静态检查，不代表长期漂移验收。
- 用户明确确认：“都稳定，没有明显漂移或抖动”。静态检查完成，可以开始逐轴小步测试。
- 23:26:46的F2使状态进入inference（68帧）。五次非零w/s输入全部发生在该次启用之前，
  command消息数为0；没有方向响应/位移的实机证据。启动前按过F2不会让新会话自动启用，
  必须在standby之后重新按F2。
- Wave最大关节保持误差0.00008028 rad，最大发布间隔20.67 ms，未观测到保持失败或反馈超时。
- 对实际启动脚本的日志重定向进行PTY集成复现：原 `tee` 随Ctrl-C提前退出，主程序异常退出
  （测试退出码−6）；改用 `tee -i` 后主程序正常退出、记录包含 `main: shutdown complete`，
  终端属性恢复。复现与修复单项日志为 `test-console-ctrl-c-before.log` / `test-console-ctrl-c-fixed.log`。
  完整插件集成组再次通过（14.29秒），日志 `build/franka_wave/tests-console-ctrl-c-fixed.log`。
  测试仅加载无硬件插件配置，不运行机器人控制。

23:32运行与终端显示修复：

- 会话 `session-20261222-233236-26477` 中，负载一致，F2已完成启用和暂停，
  生成9个X方向关节目标。其后暂停状态中的a/d输入未生成目标。未观测到Wave反馈故障。
- 连续s输入包含终端自动重复，不能把这组动作认作独立单次1 mm试验；本记录不据此
  宣称位移精度或六轴控制已通过。下一轮须在清晰状态提示下逐次短按验证。
- 用户反馈SDK成功轮询和慢查询提示刷屏，遮蔽了F2状态。专用入口现通过
  `scripts/franka_wave_console.py` 归档每一行原始输出，并显示中文状态与按键处理结果。
  成功的SDK控制源轮询和不超过500 ms的重复成功慢查询仅归档；首次显示说明。
  错误、未知警告、失败返回和超过500 ms的查询仍显示；退出期间已知重复会话关闭日志合并提示。
- 笛卡尔插件在专用配置中启用 `log_key_events`，明确报告目标已生成或具体拒绝原因；
  未改变按键映射、步长、状态门控、实时回调及超时限制。停止期间收到排队消息直接返回，
  不再错误打印“解析RobotObservation失败”。
- 实际422行日志回放中，重复查询不会淹没状态确认；原始日志完整保留。验证覆盖原文归档、
  重复提示收起、实际故障保留、按键拒绝/目标生成、真实PTY下Ctrl-C退出与终端恢复。
  五组测试通过，构建日志 `build/franka_wave/console-view-build-tests.log`；后续显示及退出
  修正的集成复测通过（14.35秒），记录为 `build/franka_wave/tests-console-view-final.log`。

现场验收待填：

| 验收项 | 时间 / 操作者 | 实测值 / 记录路径 | 结论 |
|---|---|---|---|
| 安装坐标与设备身份 | 2026-12-22 / 用户确认、只读采集 | 配置mount.evidence及23:10预检归档 | 已确认孔位对齐、身份通过 |
| Desk 空末端、Wave 负载读回 | 2026-12-22 23:26 / 自动读回 | session-20261222-232627-24711.summary.json，matches=true | 通过 |
| 静态保持漂移、手势、外力 | 2026-12-22 23:26 / 遥测、用户现场确认 | 4.589秒，最大0.09064 mm；用户确认无明显漂移/抖动 | 短时静态检查通过 |
| X / Y / Z 正负 1 mm 输入 | 待填 | 待填 | 未验收 |
| 底座 X / Y / Z 正负 0.02 rad 输入 | 待填 | 待填 | 未验收 |
| F2 暂停、暂停按键、恢复 | 待填 | 待填 | 未验收 |
| Wave 故障、恢复与负载重应用 | 待填 | 待填 | 未验收 |
| 控制链路最终确认 | 待填 | 必须包含上述真实运动证据 | 未通过现场验收 |
