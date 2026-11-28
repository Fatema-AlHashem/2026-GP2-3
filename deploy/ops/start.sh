#!/usr/bin/env bash
# Foreground start for hosts without systemd (e.g. container-based GPU instances). Same steps as
# eyecept.service: load the private environment, run the preflight (GPU verification), then gunicorn.
# Run as root; the application itself runs as the unprivileged 'eyecept' user.
set -euo pipefail
home=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
env_file=${EYECEPT_ENV_FILE:-$home/config/eyecept.env}
[[ -r $env_file ]] || { echo "Missing $env_file (run ops/configure.py first)." >&2; exit 1; }
set -a
# shellcheck disable=SC1090
. "$env_file"
set +a
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export HOME=$home/cache MPLCONFIGDIR=$home/cache/mpl YOLO_CONFIG_DIR=$home/cache/yolo
install -d -m 0750 -o eyecept -g www-data /run/eyecept
cd "$home/app"
umask 0077
runuser -u eyecept -- "$home/venv/bin/python" "$home/ops/preflight.py"
exec runuser -u eyecept -- "$home/venv/bin/gunicorn" -c "$home/ops/gunicorn.conf.py" main:app
