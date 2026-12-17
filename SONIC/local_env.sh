# Local env for this PC. Use INSTEAD of GR00T-WholeBodyControl/gear_sonic_deploy/scripts/setup_env.sh:
#   source ~/IMU_Humanoid/SONIC/local_env.sh && cd ~/IMU_Humanoid/GR00T-WholeBodyControl/gear_sonic_deploy && just build
#
# Why not setup_env.sh / deploy.sh: they auto-source /opt/ros/humble, and this PC's
# ROS2 Humble ships its own CycloneDDS. That breaks SONIC twice:
#   - build:   /opt/ros/humble/include/dds/features.h shadows glibc <features.h>
#   - runtime: /opt/ros/humble/lib/.../libddsc.so.0 replaces unitree_sdk2's libddsc
#              -> "free(): invalid next size" at startup
# So ROS2 I/O is disabled here (HAS_ROS2=0); keyboard / gamepad / zmq I/O are unaffected.
#
# Source this in EVERY SONIC terminal, including the MuJoCo sim one: ~/.bashrc sources
# /opt/ros/humble/setup.bash, so an interactive shell already has /opt/ros/... on
# LD_LIBRARY_PATH. Left there, the sim's Python cyclonedds also loads ROS's libddsc
# instead of .venv_sim/cyclonedds -> "Segmentation fault" right after startup.

# Print a ':'-separated path list without its /opt/ros/ entries.
_sonic_strip_ros() {
    local out="" part parts
    IFS=':' read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        case "$part" in
            "" | /opt/ros/*) ;;
            *) out="${out:+$out:}$part" ;;
        esac
    done
    printf '%s' "$out"
}

export TensorRT_ROOT="$HOME/TensorRT"        # TensorRT 10.13.0.35 (exact version required on x86_64)
export CUDAToolkit_ROOT="$HOME/cuda-12.9"    # conda prefix: cuda-nvcc + cuda-cudart-dev 12.9
export CUDA_HOME="$CUDAToolkit_ROOT"
export HAS_ROS2=0
_sonic_rest="$(_sonic_strip_ros "${CMAKE_PREFIX_PATH:-}")"
export CMAKE_PREFIX_PATH="/opt/onnxruntime${_sonic_rest:+:$_sonic_rest}"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
_sonic_rest="$(_sonic_strip_ros "${LD_LIBRARY_PATH:-}")"
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:$CUDAToolkit_ROOT/lib:/opt/onnxruntime/lib${_sonic_rest:+:$_sonic_rest}"
unset _sonic_rest
unset -f _sonic_strip_ros
