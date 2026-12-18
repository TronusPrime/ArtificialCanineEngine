ACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
[ -f "$ACE_ROOT/ros/install/setup.bash" ] && source "$ACE_ROOT/ros/install/setup.bash"
export PYTHONPATH="$ACE_ROOT/src:$ACE_ROOT/vision/src:$PYTHONPATH"
