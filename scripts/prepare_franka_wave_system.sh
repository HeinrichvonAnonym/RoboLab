#!/usr/bin/env bash
# Run explicitly with sudo. Never reboots, removes kernels, or changes GRUB defaults.
set -euo pipefail
usage() {
  echo "Usage: sudo $0 realtime --user USER [--try-nvidia-rt-build]"
  echo "       sudo $0 network --wave-ip IP --wave-host-cidr CIDR --wave-interface IFACE"
}
[[ $# -gt 0 ]] || { usage; exit 2; }
action=$1; shift
target_user=${SUDO_USER:-}
try_nvidia=false
wave_ip= wave_cidr= wave_interface=
while (($#)); do
  case "$1" in
    --user) target_user=${2:?}; shift ;;
    --try-nvidia-rt-build) try_nvidia=true ;;
    --wave-ip) wave_ip=${2:?}; shift ;;
    --wave-host-cidr) wave_cidr=${2:?}; shift ;;
    --wave-interface) wave_interface=${2:?}; shift ;;
    --help|-h) usage; exit 0 ;;
    *) usage; exit 2 ;;
  esac
  shift
done
[[ $EUID == 0 ]] || { echo "Run this preparation command with sudo." >&2; exit 1; }
case "$action" in
  realtime)
    [[ -n $target_user && $target_user != root ]] || { echo "Specify --user for the control operator." >&2; exit 2; }
    id "$target_user" >/dev/null
    . /etc/os-release
    [[ $ID == ubuntu && $VERSION_ID == 22.04 ]] || { echo "This installer is for Ubuntu 22.04." >&2; exit 1; }
    groupadd -f realtime
    usermod -aG realtime "$target_user"
    install -d /etc/security/limits.d
    cat >/etc/security/limits.d/90-robolab-realtime.conf <<'LIMITS'
@realtime soft rtprio 99
@realtime hard rtprio 99
@realtime soft memlock unlimited
@realtime hard memlock unlimited
LIMITS
    # The override is scoped to this explicitly requested build attempt. It is
    # not saved in dkms.conf and does not disable libfranka's RT enforcement.
    if $try_nvidia; then
      env IGNORE_PREEMPT_RT_PRESENCE=1 DEBIAN_FRONTEND=noninteractive \
        apt-get install -y --no-remove linux-realtime linux-headers-realtime
    else
      env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-remove linux-realtime linux-headers-realtime
    fi
    rt_kernel=$(basename "$(ls -1 /boot/vmlinuz-*-realtime | sort -V | tail -n 1)" | sed 's/^vmlinuz-//')
    [[ -f /boot/initrd.img-$rt_kernel ]] || { echo "Realtime initramfs missing; do not switch kernels." >&2; exit 1; }
    for module in e1000e r8152 ax88179_178a cdc_ether cdc_ncm rt2800usb; do
      modinfo -k "$rt_kernel" "$module" >/dev/null
    done
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
      if $try_nvidia; then env IGNORE_PREEMPT_RT_PRESENCE=1 dkms autoinstall -k "$rt_kernel"; fi
      modinfo -k "$rt_kernel" nvidia >/dev/null || { echo "NVIDIA missing for $rt_kernel; keep current kernel." >&2; exit 1; }
      modprobe --dry-run --set-version "$rt_kernel" nvidia
      dkms status -k "$rt_kernel"
    fi
    echo "Prepared $rt_kernel. Current kernel: $(uname -r)."
    echo "No reboot/default change performed. After manually booting the realtime kernel, log in again and run start_franka_wave.sh --check."
    echo "GPU operation and real-time scheduling still require verification after boot."
    ;;
  network)
    [[ -n $wave_ip && -n $wave_cidr && -n $wave_interface ]] || { usage; exit 2; }
    python3 - "$wave_ip" "$wave_cidr" <<'PY'
import ipaddress,sys
peer=ipaddress.ip_address(sys.argv[1]); host=ipaddress.ip_interface(sys.argv[2])
assert peer.version==4 and host.version==4 and peer in host.network and peer!=host.ip
assert not host.network.overlaps(ipaddress.ip_network('172.16.0.0/24'))
PY
    [[ $wave_interface != eno1 && -d /sys/class/net/$wave_interface ]] || exit 2
    echo "Use only an IP verified by Wave heartbeat discovery; this command never changes the device IP."
    backup_dir="/var/lib/robolab/network-$(date +%Y%m%d-%H%M%S)"
    install -d -m 700 "$backup_dir"
    cp -a /etc/NetworkManager/system-connections/. "$backup_dir/"
    wave_connection=$(nmcli -g GENERAL.CONNECTION device show "$wave_interface")
    [[ -n $wave_connection && $wave_connection != -- ]] || { echo "No NetworkManager connection for $wave_interface" >&2; exit 1; }
    nmcli connection modify "$wave_connection" connection.interface-name "$wave_interface" \
      ipv4.method manual ipv4.addresses "$wave_cidr" ipv4.gateway '' ipv4.never-default yes
    nmcli connection modify franka connection.interface-name eno1 ipv4.method manual \
      ipv4.addresses 172.16.0.150/24 ipv4.gateway '' ipv4.never-default yes
    nmcli connection up "$wave_connection" ifname "$wave_interface"
    ip route get "$wave_ip"
    ip route get 172.16.0.50
    echo "Connection backups: $backup_dir"
    ;;
  *) usage; exit 2 ;;
esac
