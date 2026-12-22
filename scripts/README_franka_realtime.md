# 本机 Franka 实时内核准备与启动

目标内核为 Ubuntu `5.15.0-1032-realtime`，头文件、模块和 initramfs 已安装。
原 `6.8.0-149-generic` 内核及 NVIDIA 580.196.07 驱动保留。
新内核启用 `CONFIG_PREEMPT_RT=y`、`CONFIG_HZ=1000`。

按已确认的方案，仅在构建命令环境中设置
`IGNORE_PREEMPT_RT_PRESENCE=1`，现有 NVIDIA 驱动已通过 DKMS 构建并安装到 RT 内核。
构建通过只代表预启动检查通过；显卡、网络和实时调度的实际运行要在重启后验收。
后续 RT 内核升级仍需重新检查 NVIDIA DKMS，不能假定后续构建自动通过。

## 启动前

```bash
cd /home/heinrich/RoboLab
./scripts/boot_franka_realtime_once.sh --check
sudo ./scripts/boot_franka_realtime_once.sh --select
```

`--select` 仅写入下一次启动项，不重启、不修改永久默认项。
GRUB 进入这次启动时会清除该项；之后默认仍启动原 generic 内核。
取消尚未使用的一次性选择：

```bash
sudo ./scripts/boot_franka_realtime_once.sh --cancel
```

保存工作并自行安排重启。当前 shell 即使已安装好权限配置，仍可能显示
`ulimit -r = 0`；必须在重启后重新登录，不要使用遗留的 tmux/screen 会话。

## 重启后验收（以 heinrich 普通用户运行）

```bash
cd /home/heinrich/RoboLab
/usr/bin/python3 scripts/check_franka_realtime.py --running
```

检查应包括：

- 运行内核为 `5.15.0-1032-realtime`，`/sys/kernel/realtime` 为 `1`。
- `nvidia-smi` 正常读取 GPU；模块版本与 RT 内核一致。
- `eno1`、Wave USB 网口、Wi-Fi 接口存在，对应驱动可用。设备断电时无 carrier 不代表驱动缺失。
- 当前用户 `rtprio=99`、`memlock=unlimited`，能启动 FIFO 99 进程。

报告写入 `build/franka_wave/realtime-running.json`，该检查不会连接机器人或发送控制指令。
通过后再运行 `./start_franka_wave.sh --check` 检查机器人本身；安装变换、Desk 负载等阻断仍有效。

若新内核无法进入桌面，可再次重启回原默认内核；也可在开机时按 Esc 显示 GRUB，
选择 `Advanced options for Ubuntu` 下的 `6.8.0-149-generic`。一次性选择并不提供自动检测死机或自动重启功能。
确认 RT 内核实际运行正常之后，再决定是否改为长期默认。
