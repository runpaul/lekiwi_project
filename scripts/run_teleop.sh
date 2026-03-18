#!/usr/bin/env bash
# Launch LeKiwi teleop with MuJoCo viewer on macOS.
# mjpython needs the shared libpython; this script finds it automatically.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

source ~/lekiwi_env/bin/activate

# mjpython on macOS needs DYLD_LIBRARY_PATH pointing to libpython
export DYLD_LIBRARY_PATH="$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")"

exec mjpython "$PROJECT_DIR/scripts/teleop_sim.py" "$@"
