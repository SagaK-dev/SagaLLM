#!/usr/bin/env bash
# Reuse the verified f4 pins. The fixed-host audit builds its own measured venv.
set -euo pipefail
if [[ $# != 1 && ! ( $# == 2 && $2 == --download-only ) ]]; then
  echo "usage: $0 PREFIX [--download-only]" >&2
  exit 2
fi
pins="$1-pins"
wheels="$1-wheels"
python -m scripts.audit_curriculum_f5_evidence extract --archive "$1-inputs/f4.zip" --output "$pins"

# The verified lists are disjoint. Wait for both downloads before installing.
mkdir -- "$wheels"
download=(python -m pip download --only-binary=:all: --require-hashes --no-deps --dest "$wheels")
"${download[@]}" --index-url https://download.pytorch.org/whl/cpu -r "$pins/torch.lock" &
torch_pid=$!
status=0
"${download[@]}" --index-url https://pypi.org/simple -r "$pins/pypi.lock" || status=$?
wait "$torch_pid" || status=$?
if (( status != 0 )) || [[ ${2:-} == --download-only ]]; then
  exit "$status"
fi

python -m venv "$1-venv"
py="$1-venv/bin/python"
"$py" -m pip install --no-index --find-links "$wheels" --require-hashes --no-deps -r "$pins/requirements.lock"
"$py" -m pip check
"$py" -m scripts.audit_curriculum_wheel_lock --wheelhouse "$wheels" \
  --lock "$pins/requirements.lock" --manifest "$pins/wheels.json" --verify
