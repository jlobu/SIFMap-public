#!/bin/bash
###############################################################################
# SIFMap Container Launcher
#
# This script builds (optionally), updates (optionally), and launches the SIFMap
# processing container. It provides a convenient wrapper around `podman run` /
# `docker run` and forwards all remaining command-line arguments to the
# container entrypoint.
#
# The container entrypoint supports the following commands:
#
#   default
#       Run the example processing pipeline using the bundled example dataset.
#
#   test
#       Same as default. Run the example processing pipeline using the bundled
#       example dataset.
#
#   preprocess
#       Run the UAV preprocessing pipeline.
#
#   preprocess_radiance
#       Run the radiance preprocessing pipeline.
#
#   process
#       Run the UAV processing pipeline with the supplied configuration file.
#
#   jupyter-notebook
#       Start a Jupyter Notebook server inside the container.
#
#   interactive
#       Open an interactive shell inside the container.
#
# Any unrecognized first argument is interpreted by the container as the
# processing configuration file and is passed directly to
# run_UAV_processing.py.
#
# ---------------------------------------------------------------------------
# Usage
#
#   ./SIFMap_runner.sh -c <config.sh> [options] <entrypoint-command> [args...]
#
# Examples
#
#   # Run a processing configuration
#   SIFMap_runner.sh -c env.sh process /data/project/config.yaml
#
#   # Equivalent shorthand (configuration file interpreted by the entrypoint)
#   SIFMap_runner.sh -c env.sh /data/project/config.yaml
#
#   # Run preprocessing
#   SIFMap_runner.sh -c env.sh preprocess /data/project/config.yaml
#
#   # Run radiance preprocessing
#   SIFMap_runner.sh -c env.sh preprocess_radiance /data/project/config.yaml
#
#   # Rebuild and pull before running
#   SIFMap_runner.sh -c env.sh -u -g process /data/project/config.yaml
#
#   # Start a Jupyter notebook
#   SIFMap_runner.sh -c env.sh -p 8888:8888 jupyter-notebook
#
#   # Open an interactive shell
#   SIFMap_runner.sh -c env.sh -i
#
#
# ---------------------------------------------------------------------------
# Options
#
#   -c <file>
#       Shell configuration file containing environment-specific settings.
#       This option is required.
#
#   -u
#       Rebuild the image before launching the container.
#
#   -g
#       Update the local Git repository by performing a `git pull` before
#       building or running.
#
#   -i
#       Open an interactive shell inside the container.
#
#   -p <host_port:container_port>
#       Publish a container port (e.g. 8888:8888 for Jupyter).
#
#   -G
#       Disable GPU passthrough even if a GPU is available.
#
# ---------------------------------------------------------------------------
# GPU
#
#   GPU passthrough is auto-enabled when the host exposes an nvidia runtime and
#   nvidia-smi works (required for RoMa-based pairing). Override the device set
#   with NVIDIA_VISIBLE_DEVICES in the env config (e.g. "0" or "all"), or force-
#   disable with -G. To actually use CUDA, DOCKERFILE must point to a CUDA image
#   (e.g. Dockerfile_cuda); passthrough alone does not install CUDA.
#
# ---------------------------------------------------------------------------
# Configuration file
#
# The configuration file specified with `-c` is sourced by this script and must
# define at least the following variables:
#
#   REPO_DIR     Path to the repository containing the Dockerfile.
#   IMAGE_NAME   Name of the image.
#   DOCKERFILE   Relative path to the Dockerfile within REPO_DIR.
#   DOCKEREXEC   A docker executable, i.e., 'docker' or 'podman'
#   DATA_DIR     Directory to mount as /data.
#   USER_DIR     Directory to mount as /user.
#   SHM          Shared memory size passed via --shm-size.
#
# See config/env_config_template.sh for an example.
# ---------------------------------------------------------------------------
# Mounted directories
#
#   Host repository  -> /app
#   DATA_DIR         -> /data
#   USER_DIR         -> /user
#
# The repository is mounted into the container, allowing local source changes
# to be used immediately without rebuilding the image (unless dependencies or
# the image itself change).
###############################################################################

UPDATE=false
GITUPDATE=false
INTERACTIVE=false
GPU_DISABLE=false
PORT=""
CONFIG_FILE=""
ARGS=()

# Function to display usage
usage() {
    echo "Usage: $0 -c <config.sh> [-u] [-g] [-i] [-G] [-p PORT] <command> [args...]"
    echo "  -c FILE   Environment configuration (required)"
    echo "  -u        Rebuild the image before running"
    echo "  -g        Pull the newest git commit"
    echo "  -i        Open an interactive shell"
    echo "  -G        Disable GPU passthrough"
    echo "  -p PORT   Publish container port (e.g. 8888:8888)"
    echo "  command   default | test | preprocess | preprocess_radiance | process |"
    echo "            jupyter-notebook | interactive | <config.yaml>"
    exit 1
}

# Parse command-line options
while getopts "ugip:c:G" opt; do
    case "$opt" in
        u) UPDATE=true ;;
        g) GITUPDATE=true ;;
        i) INTERACTIVE=true ;;
        p) PORT="$OPTARG" ;;
        c) CONFIG_FILE="$OPTARG" ;;
        G) GPU_DISABLE=true ;;
        *) usage ;;
    esac
done

# Load environment configuration
[ -n "$CONFIG_FILE" ] || { echo "Missing -c <config.sh>"; exit 1; }
source "$CONFIG_FILE" || {
    echo "Cannot load config: $CONFIG_FILE"
    exit 1
}

# Shift to process remaining arguments
shift $((OPTIND - 1))
ARGS=("$@")

# Update the repository if needed
if [ "$GITUPDATE" = true ]; then
    echo "Updating repository..."
    git -C "$REPO_DIR" pull || { echo "Git pull failed!"; exit 1; }
fi

# Rebuild the image if requested
if [ "$UPDATE" = true ]; then
    echo "Rebuilding the image..."
    $DOCKEREXEC build -t "$IMAGE_NAME" -f "$REPO_DIR/$DOCKERFILE" "$REPO_DIR" \
        || { echo "Image build failed!"; exit 1; }
    echo "Pruning dangling images..."
    $DOCKEREXEC image prune -f
fi

# ---------------------------------------------------------------------------
# GPU detection
# Enable NVIDIA passthrough only when the runtime exists and a GPU is usable.
# ---------------------------------------------------------------------------
gpu_supported() {
    # 1. nvidia runtime binary must exist
    [ -x /usr/bin/nvidia-container-runtime ] || return 1
    # 2. host must actually see a GPU
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    nvidia-smi -L >/dev/null 2>&1 || return 1
    return 0
}

USE_GPU=false
if [ "$GPU_DISABLE" = false ] && gpu_supported; then
    USE_GPU=true
fi

# Default to all GPUs unless the env config pinned a specific set.
NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-all}"

# ---------------------------------------------------------------------------
# Build the run command as an array (safe against quoting/word-splitting bugs)
# ---------------------------------------------------------------------------
RUN_CMD=("$DOCKEREXEC" run --rm --shm-size="$SHM" -it)

if [ "$USE_GPU" = true ]; then
    echo "GPU passthrough enabled (NVIDIA_VISIBLE_DEVICES=$NVIDIA_VISIBLE_DEVICES)"
    RUN_CMD+=(--runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$NVIDIA_VISIBLE_DEVICES")
else
    if [ "$GPU_DISABLE" = true ]; then
        echo "GPU passthrough disabled (-G)"
    else
        echo "No usable NVIDIA GPU/runtime detected; running CPU-only"
    fi
fi

# If a port was specified, add it to the run command
[ -n "$PORT" ] && RUN_CMD+=(-p "$PORT")

RUN_CMD+=(
    -v "$REPO_DIR:/app"
    -v "$DATA_DIR:/data"
    -v "$USER_DIR:/user"
    "$IMAGE_NAME"
)

# Run the container
if [ "$INTERACTIVE" = true ]; then
    echo "Running container interactively..."
    exec "${RUN_CMD[@]}" interactive
else
    echo "Running container with arguments: ${ARGS[*]}"
    echo "Running: ${RUN_CMD[*]} ${ARGS[*]}"
    exec "${RUN_CMD[@]}" "${ARGS[@]}"
fi
