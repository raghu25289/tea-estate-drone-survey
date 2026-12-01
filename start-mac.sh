#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Run this in a native Terminal on an Apple Silicon Mac." >&2
    exit 1
fi

if ! xcode-select -p >/dev/null 2>&1; then
    xcode-select --install || true
    echo "Finish the Apple Command Line Tools installation, then run bash start-mac.sh again."
    exit 0
fi

if [[ -x /opt/homebrew/bin/brew ]]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
fi
if ! command -v brew >/dev/null; then
    echo "Installing Homebrew. Its installer may ask for your Mac password."
    installer="$(mktemp -t tea-homebrew)"
    trap 'rm "$installer"' EXIT
    curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh -o "$installer"
    /bin/bash "$installer"
    rm "$installer"
    trap - EXIT
    eval "$(/opt/homebrew/bin/brew shellenv)"
fi

if ! brew list --versions gz-jetty >/dev/null 2>&1; then
    echo "Installing Gazebo Jetty. The first installation can take a while."
    brew tap osrf/simulation
    if brew commands | grep -Fx trust >/dev/null; then
        brew trust osrf/simulation
    fi
    brew install osrf/simulation/gz-jetty
fi

missing=()
if ! command -v pkg-config >/dev/null; then missing+=(pkgconf); fi
if ! command -v ffmpeg >/dev/null; then missing+=(ffmpeg); fi
if [[ -z "${TEA_PYTHON:-}" ]] && ! brew list --versions python@3.12 >/dev/null 2>&1; then
    missing+=(python@3.12)
fi
if [[ ${#missing[@]} -gt 0 ]]; then brew install "${missing[@]}"; fi

if [[ -n "${TEA_PYTHON:-}" ]]; then
    python="$TEA_PYTHON"
else
    if [[ ! -x .venv/bin/python ]]; then
        "$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
    fi
    python="$PWD/.venv/bin/python"
fi
if ! "$python" -c 'import cv2, matplotlib, numpy' >/dev/null 2>&1; then
    "$python" -m pip install -r requirements.txt
fi

mkdir -p .run
if [[ ! -f survey/tea_estate.sdf || build_estate.py -nt survey/tea_estate.sdf ]]; then
    "$python" build_estate.py
fi
if [[ ! -x digital-twin/capture || capture.cpp -nt digital-twin/capture ]]; then
    echo "Building the four-camera receiver."
    c++ -std=c++17 capture.cpp -o digital-twin/capture $(pkg-config --cflags --libs gz-transport gz-msgs)
fi

export TEA_PORT="${TEA_PORT:-8765}"
export GZ_IP=127.0.0.1
export GZ_SIM_RESOURCE_PATH="$PWD/survey${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export GZ_PARTITION="tea-estate-$$"
url="http://127.0.0.1:$TEA_PORT"
if curl --noproxy '*' -s --connect-timeout 1 -o /dev/null "$url/status"; then
    echo "Port $TEA_PORT is already in use. Stop the earlier run, or run TEA_PORT=8766 bash start-mac.sh."
    exit 1
fi

gazebo_pid=
viewer_pid=
cleanup() {
    if [[ -n "$viewer_pid" ]]; then kill "$viewer_pid" 2>/dev/null || true; fi
    if [[ -n "$gazebo_pid" ]]; then kill "$gazebo_pid" 2>/dev/null || true; fi
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 0' INT TERM

echo "Starting the estate and its four camera feeds."
gz sim -s -r "$PWD/survey/tea_estate.sdf" >.run/gazebo.log 2>&1 &
gazebo_pid=$!
"$python" digital-twin/live.py >.run/viewer.log 2>&1 &
viewer_pid=$!

for (( attempt=1; attempt<=120; attempt++ )); do
    if ! kill -0 "$gazebo_pid" "$viewer_pid" 2>/dev/null; then
        echo "The demo stopped during startup. See .run/gazebo.log and .run/viewer.log." >&2
        exit 1
    fi
    if curl --noproxy '*' -fs --max-time 2 "$url/status" | grep -q '"stitched"'; then
        echo "The demo is running at $url"
        echo "Leave this Terminal window open. Press Control+C here to stop."
        if [[ "${TEA_NO_BROWSER:-0}" != 1 ]]; then open "$url"; fi
        wait "$viewer_pid"
        exit $?
    fi
    sleep 1
done
echo "No synchronized frames arrived. See .run/gazebo.log and .run/viewer.log." >&2
exit 1
