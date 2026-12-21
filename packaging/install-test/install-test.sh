#!/bin/sh
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# The package install test (D-074, M3.11), run as root in the install-test image
# with no network and /in holding llmp_<version>_<arch>.deb, the version it must
# report and the CUDA driver stub (libcuda.so.1), and a volume at
# /var/lib/llmp, since the container's own overlay filesystem is one the
# storage roles refuse. It installs the package over a stand-in for the
# driver's libcuda.so.1, checks the installed layout (D-063) and conffile
# preservation, runs the executables, reinstalls it as an upgrade, then removes
# and purges it and checks what stays. The unit is not started: there is no
# service manager here and no GPU; the runtime is run directly as `llmp`
# instead, and refuses this host at its platform step (exit 75).
set -eu

fail() { echo "install-test: FAILED: $*" >&2; exit 1; }
check() { desc=$1; shift; "$@" || fail "$desc"; echo "install-test: ok: $desc"; }
stat_is() { [ "$(stat -c '%a %U:%G' "$1")" = "$2" ] || { echo "$1 is $(stat -c '%a %U:%G' "$1"), not $2" >&2; return 1; }; }

case "$(uname -m)" in
  aarch64) arch=arm64; libdir=/usr/lib/aarch64-linux-gnu ;;
  x86_64)  arch=amd64; libdir=/usr/lib/x86_64-linux-gnu ;;
  *) fail "unsupported architecture $(uname -m)" ;;
esac
check "there is no network" [ "$(ls /sys/class/net)" = lo ]
check "/var/lib/llmp is a volume, not the overlay" sh -c '! stat -f -c %T /var/lib/llmp | grep -q overlay'
echo "install-test: systemd $(dpkg-query -W -f '${Version}' systemd)"
deb=$(ls /in/llmp_*_"${arch}".deb)
version=$(cat /in/version)

# A stand-in for the NVIDIA driver's package: it provides libcuda.so.1 with
# NVIDIA's stub, which binaries load but whose cuInit fails.
mkdir -p /tmp/driver/DEBIAN "/tmp/driver${libdir}"
cp /in/libcuda.so.1 "/tmp/driver${libdir}/libcuda.so.1"
cat > /tmp/driver/DEBIAN/control <<CONTROL
Package: llmp-test-driver
Version: 580.0-1
Architecture: ${arch}
Provides: libcuda.so.1 (= 580.0-1)
Maintainer: llmpalooza install test <test@llmp.invalid>
Description: stand-in for libcuda.so.1 in the llmpalooza install test
CONTROL
dpkg-deb --root-owner-group --build /tmp/driver /tmp/driver.deb >/dev/null
check "the stand-in driver package installs" dpkg -i /tmp/driver.deb
ldconfig

check "the package installs" dpkg -i "$deb"
check "llmp is a system user without a login shell, at home in /var/lib/llmp" \
  sh -c 'getent passwd llmp | grep -Eq "^llmp:x:[0-9]+:[0-9]+:[^:]*:/var/lib/llmp:/usr/sbin/nologin$"'
check "the llmp group exists" getent group llmp
check "/var/lib/llmp is llmp's, 0755" stat_is /var/lib/llmp "755 llmp:llmp"
check "the checkpoint store is llmp's, 1777" stat_is /var/lib/llmp/checkpoints "1777 llmp:llmp"
check "the executables are root's, 0755" sh -c 'stat_is() { [ "$(stat -c "%a %U:%G" "$1")" = "$2" ]; };
  stat_is /usr/bin/llmp "755 root:root" && stat_is /usr/libexec/llmp/llmp-runtime "755 root:root"'
check "default /etc/llmp/llmp.toml is installed as a conffile" \
  sh -c 'test -f /etc/llmp/llmp.toml && dpkg-query -W -f "\${Conffiles}\n" llmp | grep -q "^ /etc/llmp/llmp.toml "'
check "/etc/llmp/llmp.toml is root's, 0644" stat_is /etc/llmp/llmp.toml "644 root:root"
check "the unit is enabled" test -L /etc/systemd/system/multi-user.target.wants/llmp.service
check "the auto-update timer is enabled" test -L /etc/systemd/system/timers.target.wants/llmp-update.timer
check "systemd accepts the units" systemd-analyze verify --man=no \
  /usr/lib/systemd/system/llmp.service \
  /usr/lib/systemd/system/llmp-update.service \
  /usr/lib/systemd/system/llmp-update.timer
check "llmp --version reports $version" sh -c "llmp --version | head -1 | grep -qxF 'llmp $version'"

set +e
llmp doctor > /tmp/doctor.txt 2>&1
doctor=$?
set -e
cat /tmp/doctor.txt
check "doctor fails without a GPU (exit 1), having reported the configuration" \
  sh -c "[ $doctor -eq 1 ] && grep -q '^  node: standalone$' /tmp/doctor.txt && grep -q '^storage$' /tmp/doctor.txt"

set +e
setpriv --reuid=llmp --regid=llmp --init-groups /usr/libexec/llmp/llmp-runtime > /tmp/runtime.txt 2>&1
runtime=$?
set -e
cat /tmp/runtime.txt
check "the runtime refuses this host at its platform step (exit 75)" \
  sh -c "[ $runtime -eq 75 ] && grep -q 'refusing to start: this host cannot run this build now' /tmp/runtime.txt"
check "the runtime made its roles" sh -c 'stat_is() { [ "$(stat -c "%a %U:%G" "$1")" = "$2" ]; };
  stat_is /var/lib/llmp/models "755 llmp:llmp" && stat_is /var/lib/llmp/spill "700 llmp:llmp" &&
  stat_is /var/lib/llmp/state "700 llmp:llmp" && stat_is /var/lib/llmp/enrollment.lock "600 llmp:llmp"'
check "doctor now finds the roles" sh -c 'llmp doctor 2>&1 | grep -q "^  installed: /var/lib/llmp/models, owner uid"'

printf '# local-edit-marker\n' >> /etc/llmp/llmp.toml
check "the package reinstalls as an upgrade" dpkg -i --force-confold "$deb"
check "user edits in /etc/llmp/llmp.toml survive upgrade" grep -q '^# local-edit-marker$' /etc/llmp/llmp.toml
check "the package removes" dpkg -r llmp
check "its files are gone" sh -c '! test -e /usr/bin/llmp && ! test -e /usr/libexec/llmp/llmp-runtime'
check "/etc/llmp/llmp.toml stays on remove" test -f /etc/llmp/llmp.toml
check "the data directory and user stay" sh -c 'test -d /var/lib/llmp/models && getent passwd llmp >/dev/null'
check "a kept conversation stands in" setpriv --reuid=llmp --regid=llmp --init-groups \
  sh -c 'umask 077 && mkdir -p /var/lib/llmp/spill/conversations/a && : > /var/lib/llmp/spill/conversations/a/slot-0.record'
check "the package purges" dpkg -P llmp
check "the data directory and user still stay" sh -c 'test -d /var/lib/llmp/models && getent passwd llmp >/dev/null'
check "the kept conversations are gone (D-105)" sh -c '! test -e /var/lib/llmp/spill/conversations && test -d /var/lib/llmp/spill'
check "the unit is no longer enabled" sh -c '! test -e /etc/systemd/system/multi-user.target.wants/llmp.service'
check "the auto-update timer is no longer enabled" sh -c '! test -e /etc/systemd/system/timers.target.wants/llmp-update.timer'
echo "install-test: passed"
