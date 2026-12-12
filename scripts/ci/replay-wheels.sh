#!/usr/bin/env bash
# Replay the two hash-locked wheel lists already verified by the calling audit.
set -euo pipefail
if [[ $# != 2 && $# != 3 ]]; then
  echo "usage: $0 PINS WHEELHOUSE [VENV]" >&2
  exit 2
fi
pins=$1
wheels=$2
mkdir -- "$wheels"
download=(python -m pip download --only-binary=:all: --require-hashes --no-deps --dest "$wheels")
"${download[@]}" --index-url https://download.pytorch.org/whl/cpu -r "$pins/torch.lock"
"${download[@]}" --index-url https://pypi.org/simple -r "$pins/pypi.lock"

# The fixed-host audit provisions and measures its own environment.
if [[ $# == 3 ]]; then
  python -m venv "$3"
  py="$3/bin/python"
  "$py" -m pip install --no-index --find-links "$wheels" --require-hashes --no-deps -r "$pins/requirements.lock"
  "$py" -m pip check
  "$py" -m scripts.audit_curriculum_wheel_lock --wheelhouse "$wheels" \
    --lock "$pins/requirements.lock" --manifest "$pins/wheels.json" --verify
fi
