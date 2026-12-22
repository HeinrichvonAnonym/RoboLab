#!/usr/bin/env bash
# Select one RT boot, retaining the persistent GRUB default and all old kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
rt_kernel=5.15.0-1032-realtime
case ${1:---check} in
  --check) exec /usr/bin/python3 scripts/check_franka_realtime.py ;;
  --select|--cancel) action=$1 ;;
  *) echo "Usage: $0 [--check | --select | --cancel] (sudo for select/cancel)" >&2; exit 2 ;;
esac
[[ $EUID == 0 ]] || { echo "Use sudo for the GRUB environment change." >&2; exit 1; }
entry=$(/usr/bin/python3 - "$rt_kernel" <<'PY'
import re,sys
from pathlib import Path
text=Path('/boot/grub/grub.cfg').read_text()
parent=re.findall(r"^submenu .*\$menuentry_id_option '([^']+)'", text, re.M)
child=re.findall(r"^\s*menuentry .*\$menuentry_id_option '(gnulinux-"+re.escape(sys.argv[1])+r"-advanced-[^']+)'", text, re.M)
assert len(child)==1, 'Expected one non-recovery entry for the RT kernel'
uuid=child[0].split('-advanced-',1)[1]
parent=[p for p in parent if p=='gnulinux-advanced-'+uuid]
assert len(parent)==1, 'Expected the Ubuntu advanced submenu'
assert 'set default="0"' in text, 'Persistent GRUB default changed; review it before selecting RT'
assert re.search(r'menuentry \'Ubuntu\'.*?linux\s+\S*6\.8\.0-149-generic',text,re.S), 'Expected preserved generic default'
print(parent[0]+'>'+child[0])
PY
)
pending=$(grub-editenv /boot/grub/grubenv list | sed -n 's/^next_entry=//p')
[[ -z $pending || $pending == "$entry" ]] || { echo "A different one-time boot is already selected: $pending" >&2; exit 1; }
if [[ $action == --cancel ]]; then
  grub-editenv /boot/grub/grubenv unset next_entry
  echo "One-time RT selection cancelled; persistent default unchanged."
  exit 0
fi
/usr/bin/python3 scripts/check_franka_realtime.py --output /var/tmp/robolab-realtime-installed.json
[[ -z $(grub-probe --target=abstraction /boot/grub/grubenv) ]] || {
  echo "GRUB environment is on an abstracted device; automatic single-boot reset needs manual review." >&2; exit 1;
}
grub-script-check /boot/grub/grub.cfg
backup="/var/lib/robolab/grub-before-rt-$(date +%Y%m%d-%H%M%S)"
install -d -m 700 "$backup"
cp -a /boot/grub/grubenv /etc/default/grub "$backup/"
grub-reboot "$entry"
[[ $(grub-editenv /boot/grub/grubenv list | sed -n 's/^next_entry=//p') == "$entry" ]]
echo "Next boot only: $rt_kernel. Persistent default remains 6.8.0-149-generic."
echo "Backup: $backup. Reboot manually when ready; this script does not reboot."
