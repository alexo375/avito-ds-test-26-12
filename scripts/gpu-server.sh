#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
host=${GPU_SSH_HOST:-ml-pc}
distro=${GPU_WSL_DISTRO:-Ubuntu-24.04}
remote_dir=${GPU_PROJECT_DIR:-/home/alex/test-task-26-12}
remote_python=${GPU_PYTHON:-/home/alex/ml_venv/bin/python}
ssh_config=${GPU_SSH_CONFIG:-$HOME/.ssh/config}

if [[ ! $host =~ ^[a-zA-Z0-9._@-]+$ || ! $distro =~ ^[a-zA-Z0-9._-]+$ ||
      ! $remote_dir =~ ^/[a-zA-Z0-9._/-]+$ || ! $remote_python =~ ^/[a-zA-Z0-9._/-]+$ ]]; then
    echo "Invalid host, WSL distribution or remote path." >&2
    exit 2
fi

ssh_args=(-F "$ssh_config" -T -o RemoteCommand=none -o BatchMode=yes -o ConnectTimeout=10)
ssh_command="ssh -F $ssh_config -T -o RemoteCommand=none -o BatchMode=yes -o ConnectTimeout=10"

case ${1:-} in
    sync)
        cd "$root_dir"
        rsync -azc --no-perms --no-owner --no-group --relative \
            --exclude='__pycache__/' --exclude='*.pyc' --exclude='.env' --exclude='.venv/' \
            -e "$ssh_command" --rsync-path="wsl -d $distro --exec rsync" \
            src/ configs/ scripts/ "$host:$remote_dir/"
        changes=$(rsync -aznrc --itemize-changes --no-perms --no-owner --no-group --relative \
            --exclude='__pycache__/' --exclude='*.pyc' --exclude='.env' --exclude='.venv/' \
            -e "$ssh_command" --rsync-path="wsl -d $distro --exec rsync" \
            src/ configs/ scripts/ "$host:$remote_dir/")
        if [[ -n $changes ]]; then
            printf 'Checksum verification failed:\n%s\n' "$changes" >&2
            exit 1
        fi
        echo 'Code and configuration checksums match. Restart an existing kernel after code changes.'
        "$root_dir/scripts/gpu-server.sh" check
        ;;
    check|smoke)
        mode=$1
        ssh "${ssh_args[@]}" "$host" \
            "wsl -d $distro --exec $remote_python -u $remote_dir/scripts/gpu_server_$mode.py"
        ;;
    *)
        echo "Usage: $0 {sync|check|smoke}" >&2
        exit 2
        ;;
esac
