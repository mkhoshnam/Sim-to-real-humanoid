#!/usr/bin/env bash
# Run a script with the (read-only) Isaac Lab python. Usage: scripts/isaac/run.sh <script.py> [args]
# GPU: set CUDA_VISIBLE_DEVICES before calling (default 0).
set -e
cd "$(dirname "$0")/../.."
PROJ=$(pwd)
source ~/Mohammad/isaaclab_ws/env_isaaclab/bin/activate
unset LD_LIBRARY_PATH ROS_DISTRO RMW_IMPLEMENTATION PYTHONPATH PYTHONHOME __NV_PRIME_RENDER_OFFLOAD
export OMNI_KIT_ACCEPT_EULA=YES __GLX_VENDOR_LIBRARY_NAME=nvidia VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# our pure-torch modules (g1pp.perception) are imported from src/ without installing anything
export PYTHONPATH=$PROJ/src
exec python "$@"
