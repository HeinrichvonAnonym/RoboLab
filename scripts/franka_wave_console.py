#!/usr/bin/env python3
"""Archive every console line; display concise operator events without SDK spam."""
import argparse
from pathlib import Path
import re
import signal
import sys


class ConsoleView:
    def __init__(self):
        self.slow_notice = False
        self.closing = False
        self.close_notice = False

    def render(self, raw):
        line = raw.strip()
        if not line:
            return None
        if line == "framework: stopping plugins...":
            self.closing = True
            return "[退出] 正在停止控制并关闭通信，请等待完成。"
        if self.closing and "zenoh::api::admin" in line and "Unable to publish transport event: session closed" in line:
            if self.close_notice:
                return None
            self.close_notice = True
            return "[退出] 通信会话正在关闭；重复的会话关闭日志已归档。"
        if re.fullmatch(r"Control sourceret:ret0,\s*value:4", line):
            return None
        sdk = re.match(r"^\[\d{4}[^]]*\]\s+\[(\w+)\]\s+(.*)$", line)
        if sdk:
            level, message = sdk.groups()
            if level == "info":
                return None
            slow = re.fullmatch(r"\[GET_STATUS\] slow ok status=1 elapsed=(\d+)ms \(HOL/IPC risk vs TcpClient timeout\)", message)
            if level == "warning" and slow and int(slow[1]) <= 500:
                if self.slow_notice:
                    return None
                self.slow_notice = True
                return "[SDK 提示] 检测到慢速但成功的状态查询；重复提示仅写入完整日志。实际故障继续显示。"
            return raw.rstrip("\n")  # Keep all errors, unknown warnings and >500 ms queries.

        state = re.match(r"^franka: state=(\w+) epoch=", line)
        if state:
            phase = state[1]
            labels = {
                "init": "初始化中 (state=init)；方向键尚未启用。",
                "standby": "已暂停 (state=standby)，保持当前位置；按 F2 启用方向键。",
                "inference": "已启用 (state=inference)；方向键生效，按 F2 暂停。",
            }
            return "\n[机械臂] " + labels.get(phase, phase)
        if line.startswith("keyboard_plugin: F2 -> trigger"):
            if "(published)" in line:
                return "[F2 已收到] 已发送切换请求；以【机械臂】确认的状态为准。"
            return "[故障] F2 请求发送失败：" + line
        key = re.match(r"keyboard_plugin: key '([^']+)' -> (\w+) \(published\)", line)
        if key:
            return f"[按键 {key[1]}] 方向请求已收到。"

        decision = re.fullmatch(r"cartesian_input: (accepted|rejected) stamp=(\d+) reason=(\w+) delta=\[([^]]*)\]", line)
        if decision:
            outcome, _, reason, values = decision.groups()
            if outcome == "accepted":
                try:
                    numbers = [float(v) for v in values.split(",")]
                    axes = ["X", "Y", "Z", "绕 X", "绕 Y", "绕 Z"]
                    description = "，".join(f"{axes[i]} {v * (1000 if i < 3 else 1):+.3g} {'mm' if i < 3 else 'rad'}"
                                            for i, v in enumerate(numbers) if v)
                    return "[目标已生成] " + description + "（请求增量，实际位移以遥测为准）"
                except (ValueError, IndexError):
                    return line
            reasons = {
                "not_enabled": "键盘未启用或已暂停；等待【已暂停】后按 F2，再按方向键。",
                "state_stale": "机械臂反馈过期；等待新鲜反馈。",
                "key_stale": "该按键已过期或属于先前会话；请重新短按。",
                "duplicate": "重复的按键消息。",
                "not_seeded": "尚未收到可用的机械臂初始姿态。",
                "nonfinite": "输入包含无效数值。",
                "step_limit": "输入超过单步限制。",
                "solve_failed": "未能生成有效关节目标。",
                "publish_failed": "关节目标发送失败。",
            }
            return "[未执行] " + reasons.get(reason, reason)

        if line.startswith("franka: control stopped:") or line.startswith("wave hold_current:"):
            return "\n[故障] " + line
        if line.startswith("franka: resolve the fault/user stop"):
            return "[恢复] 排除故障后按 F2 重试；重新看到【已暂停】后，另按 F2 启用。"
        if line.startswith("franka: waiting for fresh"):
            return "[等待] 正在等待 Wave 保持就绪；此时方向键不会执行。"
        if line.startswith("franka: applying Wave load"):
            return "[负载] 正在应用 Wave 负载并等待读回确认。"
        if line.startswith("franka: verified Wave load"):
            return "[负载已确认] " + line.split("verified Wave load ", 1)[1]
        if line.startswith("keyboard_plugin: ready, listening"):
            return "[键盘] 已连接。等待机械臂【已暂停】后按 F2；Ctrl-C 退出。"
        if line.startswith("main: loading bringup:"):
            return "[启动] Panda + Wave 连接与就绪检查中。"
        if line == "main: shutdown complete":
            return "[退出] 所有插件已正常停止。"
        if line.startswith("wave: mode=hold_current"):
            return "[Wave] 正在连接并建立当前手势保持。"
        if line.startswith(("framework: loaded plugin ", "franka_plugin: initialized ",
                            "keyboard_plugin: initialized ", "cartesian_control_plugin: initialized ",
                            "cartesian_control_plugin: loaded ", "franka: session ready, state=")):
            return None
        if line in ("main: plugins initialized; press Ctrl-C (or send SIGTERM) to stop.",
                    "keyboard_plugin: run loop started", "cartesian_control_plugin: run loop started",
                    "UDP socket created and broadcast mode enabled!"):
            return None
        return raw.rstrip("\n")  # Never drop unrecognized diagnostics.


def main():
    # Like tee -i: keep the pipe alive until the foreground plugins finish cleanup.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    view = ConsoleView()
    with args.log.open("a", encoding="utf-8", buffering=1) as archive:
        for raw in sys.stdin:
            archive.write(raw)
            visible = view.render(raw)
            if visible is not None:
                print(visible, flush=True)


if __name__ == "__main__":
    main()
