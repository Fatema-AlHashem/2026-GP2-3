#!/usr/bin/env bash
# Install (or reinstall) Eyecept from the extracted, verified package on a Linux x86-64 GPU host.
# Provider-independent: every location comes from EYECEPT_HOME (default /srv/eyecept). Put EYECEPT_HOME
# on the provider's PERSISTENT disk or volume so the application, virtual environment, model weights,
# configuration, database and caches survive stopping the GPU instance (see README.md, "Persistence").
#
#   sudo EYECEPT_HOME=/srv/eyecept bash ops/install.sh                       # VM with systemd
#   sudo EYECEPT_HOME=/path/on/persistent/volume bash ops/install.sh --no-systemd   # host without systemd
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo 'Run as root on the authorized host.' >&2; exit 1; }
[[ $(uname -m) == x86_64 ]] || { echo 'Linux x86-64 required.' >&2; exit 1; }
use_systemd=1
[[ ${1:-} == --no-systemd ]] && use_systemd=0
[[ -d /run/systemd/system ]] || use_systemd=0
src=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
dest=${EYECEPT_HOME:-/srv/eyecept}
case $dest in
    /*) ;;
    *) echo 'EYECEPT_HOME must be an absolute path.' >&2; exit 1 ;;
esac
[[ $dest =~ ^[A-Za-z0-9/._-]+$ ]] || { echo 'EYECEPT_HOME may contain only letters, digits and / . _ -' >&2; exit 1; }
cd "$src"
sha256sum --check --quiet SHA256SUMS
if (( use_systemd )) && systemctl is-active --quiet eyecept.service; then
    echo 'An Eyecept worker is active. Schedule an offline update first.' >&2
    exit 1
fi
python3.12 -c 'import sys; assert sys.version_info[:2] == (3,12)'
getent group www-data >/dev/null || groupadd --system www-data
id eyecept >/dev/null 2>&1 || useradd --system --user-group --home-dir "$dest/cache" --shell /usr/sbin/nologin eyecept
install -d -m 0755 "$dest" "$dest/app" "$dest/bench" "$dest/deps" "$dest/ops"
# Copy only release-manifest entries. Reinstalling never copies over operational files.
while IFS= read -r line; do
    name=${line#*  }
    install -D -m 0644 -- "$src/$name" "$dest/$name"
done < SHA256SUMS
chmod 0755 "$dest/ops/"*.sh
install -m 0644 SHA256SUMS "$dest/SHA256SUMS"
# Private configuration lives with the installation so it persists with the disk/volume; root-only.
install -d -o root -g root -m 0700 "$dest/config"
for dir in state cache cache/mpl cache/yolo cache/openvino app/snapshots app/clips app/debug_reports app/debug_uploads app/debug_identity app/debug_reid app/head_dropout_tests; do
    install -d -m 0700 -o eyecept -g eyecept "$dest/$dir"
done
# Downloads are cached on the persistent disk, so rebuilding the virtual environment does not download again.
install -d -m 0700 "$dest/cache/pip"
if ! "$dest/venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,12)' 2>/dev/null; then
    rm -rf "$dest/venv"
    python3.12 -m venv "$dest/venv"
fi
PIP_CACHE_DIR="$dest/cache/pip" "$dest/venv/bin/python" -m pip --isolated install --require-hashes --no-deps \
    --only-binary=:all: --index-url https://pypi.org/simple --find-links "$dest/deps/wheels" -r "$dest/deps/linux-cp312.lock"
if (( use_systemd )); then
    sed "s|@EYECEPT_HOME@|$dest|g" "$dest/ops/eyecept.service" > /etc/systemd/system/eyecept.service
    chmod 0644 /etc/systemd/system/eyecept.service
    systemctl daemon-reload
    echo "Installed under $dest (systemd unit eyecept.service)."
else
    echo "Installed under $dest. Without systemd, start in the foreground with $dest/ops/start.sh."
fi
if [[ ! -f /etc/credstore.encrypted/eyecept-media-keys && ! -f /run/credstore.encrypted/eyecept-media-keys ]]; then
    echo 'Media keyring not installed: the service will not start until it is (ops/media_keys.py server-install).'
fi
if command -v nvidia-smi >/dev/null; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)
    echo "NVIDIA driver $driver detected (the pinned CUDA 13.0 libraries need driver 580 or newer)."
else
    echo 'nvidia-smi not found: NVIDIA_REQUIRED mode will refuse to start until the NVIDIA driver is visible.'
fi
echo "Next: $dest/venv/bin/python $dest/ops/configure.py ..., initialize or restore the database, then $dest/venv/bin/python $dest/bench/gpu_check.py."
