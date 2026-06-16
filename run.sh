#!/usr/bin/env bash
# Run a project script using avantbot's pinocchio environment (pin-pink +
# pinocchio 2.7 + hppfcl). The analysis code/data live here in this repo; only
# the Python interpreter comes from avantbot's pixi env.
#
#   ./run.sh scripts/run_sampling.py --n 200000
#
# To make this project fully standalone instead, create a pixi.toml here with
# `pinocchio` from conda-forge and run scripts directly.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AVANTBOT="/home/ben/avantbot"
ENV="humble-kinematics"

if [ "$#" -eq 0 ]; then
  echo "usage: ./run.sh <script.py> [args...]" >&2
  exit 2
fi

cd "$AVANTBOT"
exec env PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
  pixi run -e "$ENV" python "$HERE/$1" "${@:2}"
