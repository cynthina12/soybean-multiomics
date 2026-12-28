# shellcheck shell=bash
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$CODE/config.env" ]]; then
  set -a
  source "$CODE/config.env"
  set +a
fi
if [[ -z "${PY:-}" ]]; then
  if [[ -x "$CODE/.venv/bin/python" ]]; then
    PY="$CODE/.venv/bin/python"
  elif [[ -n "${SOYBEAN_WORK:-}" && -x "${SOYBEAN_WORK}/.venv/bin/python" ]]; then
    PY="${SOYBEAN_WORK}/.venv/bin/python"
  elif [[ -x "$CODE/../paper_exp/.venv/bin/python" ]]; then
    PY="$(cd "$CODE/../paper_exp/.venv/bin" && pwd)/python"
  elif [[ -x "$CODE/../../paper_exp/.venv/bin/python" ]]; then
    PY="$(cd "$CODE/../../paper_exp/.venv/bin" && pwd)/python"
  else
    PY="python3"
  fi
fi
export PY
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
export WORK
