# Panda + W01 右手启动与键盘验证

本入口加载现有 Framework 的四个插件：Franka、Wave、笛卡尔控制、键盘。
控制与反馈继续使用 Zenoh 和 Protobuf。首轮不启动相机或手势遥操作。
原 `start_wave_teleop.sh` 入口保留。

## 本机准备

- Panda `172.16.0.50`，`eno1` 主机地址 `172.16.0.150/24`。
- Wave `192.168.10.20`，右手 W01，序列号 `WAVE01B1R-001508`。
- Wave USB 网口 `enxb89de507d2f8`，主机地址 `192.168.10.240/24`。
- NetworkManager 的 `franka`、`wave` 配置均无 IPv4 默认网关；设备 IP 不改动。
- RT 内核与 NVIDIA 的安装、单次启动、验收见 [实时内核说明](README_franka_realtime.md)。
  当前启动已通过运行验收；永久默认项仍保留原 generic 内核。

网络重新部署时，先通过广播确认实际地址，再只读核对型号和序列号。
以下命令中的参数是本机已经采集的值，其他设备不能直接照填：

```bash
sudo /usr/bin/python3 scripts/wave_probe.py --sniff-interface enxb89de507d2f8
build/wave-venv/bin/python scripts/wave_probe.py --serial WAVE01B1R-001508 --read-state
sudo scripts/prepare_franka_wave_system.sh network \
  --wave-ip 192.168.10.20 --wave-host-cidr 192.168.10.240/24 \
  --wave-interface enxb89de507d2f8
```

广播网段与主机当前网段不同、SDK 暂未发现设备时，只能先用抓到的真实地址
安排同网段临时主机地址，再执行 SDK 身份检查；不能通过猜测修改设备 IP。
系统网络准备入口会备份 NetworkManager 配置。

## 构建与无硬件检查

Wave SDK 通过官方子模块固定到 `v5.2.0` 对应的提交
`1c48c44ab7aa08e495bf603e8b68dc5290d01328`。官方 Git 仓库只包含说明文档，
头文件、共享库和 Python 扩展需要单独从
[官方 v5.2.0 Release](https://github.com/sharpa-robotics/sharpa-wave-sdk/releases/tag/v5.2.0)
取得。当前验证版本为 `VERSION=5.2.0`、`BUILD_ID=5.2.0.31`。
在新克隆的仓库中，先安装或解包该版本，再执行：

```bash
git submodule update --init third_party/sharpa-wave-sdk
./scripts/prepare_wave_sdk.sh /opt/sharpa-wave-sdk
# 未安装到 /opt 时，参数指向解包后同时含 VERSION、include/、lib/ 的目录。
```

准备脚本保留子模块的官方 README，并为 Release 文件配置子模块本地忽略规则。
主仓库只提交子模块链接；`.so`、版本化 `.so.*` 及 SDK 可执行文件保留在本机。
子模块提交只固定文档版本，运行库版本由准备脚本另外检查。

复用 `build/wave-venv`，依赖见 `requirements-wave.txt`；可用 `WAVE_PYTHON`
指定其他兼容解释器。C++ 使用系统 `/usr/bin/protoc` 及对应系统 Protobuf。

```bash
cd /home/heinrich/RoboLab
./start_franka_wave.sh --build --test
```

这会同时启用 `ROBOLAB_BUILD_FRANKA=ON` 和 `ROBOLAB_BUILD_WAVE_HARDWARE=ON`，
构建四个插件、主程序与只读检查工具，再运行 `franka_wave_*` 测试。
测试使用临时配置、独立 Zenoh 主题和模拟传感器数据；不会连接或驱动机器人。
真实 Franka 插件仅测试工厂加载；FCI、setLoad 的实机执行仍属现场验收。

## 安装与启动前提

本机安装变换已按官方模型及用户2026-12-22的现场确认填写，位于
[`config/tools/wave_w01_right.yaml`](../config/tools/wave_w01_right.yaml)。
原厂法兰直接安装；未使用定位销，但用户确认两个定位孔对齐。
对应 `Rz(-pi/2)`、零平移：模型 −X 对应 Panda +Y，模型 +Z 对应 Panda +Z。
几何来源和确认记录见 [验证记录](VALIDATION_franka_wave.md)。重装或改变朝向后必须重新核对。

`mount.flange_T_model` 表示 **Panda 法兰 F ← URDF right_hand_flange**：
若模型点坐标为 `p_model`，则 `p_F = flange_T_model * p_model`。
填写 16 个列主序数值，平移单位为米；变换最后一行为 `[0,0,0,1]`，
旋转必须正交且行列式为 +1。现场核对定位孔、安装朝向与坐标轴后，
记录 `mount.evidence` 并设置 `mount.confirmed: true`。不可用猜测的单位阵解锁。
临时测试配置中的单位阵只用于测试，不会写入实机配置。

Desk 必须选择/配置**空末端**。原0.73 kg夹爪配置已由用户清除，
2026-12-22 22:45只读确认 `m_ee=0`、`I_ee=0`、`m_load=0`。
每次启动仍会重新检查，残留末端质量或惯量会阻断启动；不要同时在 Desk
填入 Wave 的质量。仓库通过 `setLoad()` 成为 Wave 负载的唯一来源。
不连接原装夹爪接口。机器人必须已启用 FCI、处于可控制的 idle 状态。

此前拇指越界及0x0501告警已在22:45复查中消失，22关节均在模型限位内；
每次启动仍会检查实际姿态。保持模式不会夹紧到模型范围，也不自动改零点。
当前 USB 链路为100 Mbps，设备报告 `0x0902` 链路速率告警。
此告警单独记录，实时反馈超时和其他设备故障仍会撤销保持就绪状态。

## 预检与启动

```bash
./start_franka_wave.sh --check
```

预检只读，检查 RT 权限、直连路由、物理链路、插件依赖、设备身份、反馈新鲜度、
手势范围、安装变换、Desk 残留负载和 Panda 法兰 FK/雅可比。
机器人专用路由或链路不满足时跳过设备连接，不经 Wi-Fi 网关探测。
结果写入 `build/franka_wave/preflight.json`。`--check` 不要求 TTY；真实启动额外要求交互终端。

所有阻断解除后，由现场操作者在终端前台运行：

```bash
./start_franka_wave.sh
```

启动后，Wave 读取实际 22 关节并持续保持。Franka 等待手势稳定及负载就绪，
在 FCI 控制循环外调用 `setLoad()`，核对质量、质心、惯量读回，再保持机械臂当前位置。
TCP命令成功后，UDP状态可能晚几帧更新；程序会在1秒内轮询新状态，全部参数匹配后
才进入控制。持续不匹配会输出期望/实际参数并阻断，不会在循环中重复写入负载。
无需也不会执行 `arm_home`。此时已进入静态控制，但键盘增量仍暂停。
等待终端出现 `franka: verified Wave load` 及 `franka: state=standby`，再开始静态观察。

按 **F2** 启用或暂停。所有增量均在底座坐标系表达，转动绕当前法兰原点。
须在 `state=standby` 出现后按F2，并确认 `state=inference` 后再按方向键。
初始化期间的F2不会预先启用新会话；初始化或暂停期间的方向键会被丢弃。

专用入口现在用中文显示关键状态：

```text
[机械臂] 已暂停 (state=standby)，保持当前位置；按 F2 启用方向键。
[F2 已收到] 已发送切换请求；以【机械臂】确认的状态为准。
[机械臂] 已启用 (state=inference)；方向键生效，按 F2 暂停。
[目标已生成] X +1 mm（请求增量，实际位移以遥测为准）
```

按键接收、笛卡尔控制器生成目标、机械臂实测位移是不同环节。
暂停、过期、重复或无效输入会显示 `[未执行]` 及具体原因；`[目标已生成]`
仅表示笛卡尔控制器已发布关节目标，实际运动仍须通过遥测核对。

| 控制轴 | 正方向 | 负方向 | 单次增量 |
|---|---|---|---|
| X | w | s | 1 mm |
| Y | a | d | 1 mm |
| Z | o | l | 1 mm |
| 底座 X 轴转动 | q | e | 0.02 rad |
| 底座 Y 轴转动 | t | g | 0.02 rad |
| 底座 Z 轴转动 | c | v | 0.02 rad |

F2 两种终端序列均支持。Ctrl-C 正常停止四个插件、恢复终端并保存记录。
按住按键时终端自动重复会产生多个增量；首轮逐次短按，相邻动作至少间隔 1 秒。
1 mm / 0.02 rad 是 DLS 输入增量；阻尼、关节限位和跟踪误差会影响实际位移，必须实测。

## 负载与故障行为

采用官方 W01 右手带法兰 URDF，固定版本
`8007f8aba499373bf6cae0e5c2d8fd10148cae36`，原始资产和许可位于
[`assets/wave_w01_right`](../assets/wave_w01_right/README.md)。总质量 **1.309765 kg**，
包括该模型中的腕部与法兰。按实际保持手势计算连杆姿态，汇总质心及关于总质心的惯量，
再表达于 Panda 法兰坐标轴。若实物另有未建模附件，需核实后更新负载来源。

- Wave 的 `hold_current` 模式不订阅 `JointTarget`，原手势接口继续供 teleop 模式使用。
- Wave 状态和负载经 `wave/right/state`、`wave/right/tool_payload` 发布，包含设备身份、
  实测/保持角度、会话号、单调时钟、模型版本和安装变换。模拟消息不被实机 Franka 接受。
- 同一保持会话的负载不可改变。重连会重新采样手势、计算负载并创建新会话。
- Wave 故障、保持误差、控制源/模式/使能失效或 300 ms 反馈超时，会撤销就绪状态。
  机械臂从实测位置暂停，旧目标被会话号隔离；1 kHz 循环独立核对反馈截止时间。
- 控制源、模式与电机使能的TCP查询在独立线程执行，不阻塞20 ms保持与反馈循环。
  一轮三次查询实测通常约200–225 ms，偶发超过350 ms；最后一次完整校验结果超过
  500 ms即撤销就绪。每个查询返回异常时立即报告；UDP关节反馈的300 ms期限保持不变。
- 新负载需要先结束当前 FCI 会话，重新 `setLoad()` 并验证；通过后仍停在 standby，须 F2 恢复。
- 若 Franka 抛出 FCI/反射/用户停止错误，处理现场原因后按 F2 重试，控制会话建立后
  再单独按 F2 才启用键盘。不会自动错误恢复后继续旧动作。
- Zenoh 发布、Protobuf 序列化、日志和夹爪工作线程管理均在 1 kHz 回调之外。
  回调仅计算受限 PD 力矩；重力由 Franka 使用已核对的负载补偿，不重复添加。

## 现场验证与记录

先保持静止，观察机械臂漂移、Wave 手势、外力估计以及负载读回。
静态检查通过后，再由用户逐轴执行正负小步、F2 暂停、暂停时按键和再次恢复。
恢复后首先检查目标是否从当前实测姿态开始。故障联动测试须由现场操作者安排。

默认入口自动创建：

```text
build/franka_wave/session-时间-进程号.jsonl
build/franka_wave/session-时间-进程号.summary.json
build/franka_wave/session-时间-进程号.console.log
```

记录器只订阅，不发布控制指令。原始记录包含配置、手势、模型版本、计算负载、
控制柜负载读回、关节状态、法兰位姿、外力、键盘增量和控制会话。
原始终端输出完整写入 `.console.log`，便于保留SDK及Franka启动错误。
屏幕仅收起SDK常规info、成功的SDK控制源轮询，以及不超过500 ms的重复
`GET_STATUS slow ok status=1` 提示（首次显示归档说明）。所有未知警告、错误、
失败返回、停机异常及超过期限的慢查询继续显示。Ctrl-C后已知的重复会话关闭日志
合并为一条关闭提示；未知退出错误仍显示。显示层不发布控制命令，也不改变超时或控制参数。
摘要计算初始静态漂移、负载一致性、逐键实测位移/底座旋转向量及手反馈故障后的
首个非活动状态时延。重叠按键、状态缺失或控制会话中断会标为不可单步评估。
观测时延是 50 Hz 遥测的采样结果，不能等同于精确的 1 kHz 控制响应时延。

可离线重新生成摘要：

```bash
build/wave-venv/bin/python scripts/franka_wave_monitor.py \
  --analyze build/franka_wave/session-xxx.jsonl \
  --output build/franka_wave/session-xxx.summary.json
```

摘要始终为 `pending_on_site_review`。只有真人确认静态保持、六轴方向、实测位移、
暂停恢复和故障联动全部完成后，才能在验证记录中标记控制链路通过。
当前实施状态见 [验证记录](VALIDATION_franka_wave.md)。

## 首轮启动问题的识别

23:13的启动曾报 `franka: control stopped: Wave setLoad readback mismatch`。
当时负载实际已写入，但代码只核对第一帧UDP状态，过早判定失败；现已改为上述有时限的读回。
另一个问题是同步TCP查询使Wave发布间隔达到335 ms；现已移到独立线程。

SDK的 `Control sourceret:ret0, value:4` 表示查询成功、控制源为SDK。
`GET_STATUS slow ok status=1` 表示状态查询成功但耗时较长，修复后仍可能出现在原始日志中。
它本身不表示FCI失败；启动是否完成以Franka负载核对成功及 `standby` 状态为准。
若仍停在 `init` 或出现 `control stopped:`，保留本次 `.console.log` 和遥测记录继续定位。
