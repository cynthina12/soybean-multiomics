CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$CODE/config.env" ]]; then
  set -a
  source "$CODE/config.env"
  set +a
fi
if [[ -z "${PY:-}" ]]; then
  if [[ -x "$CODE/.venv/bin/python" ]]; then
    PY="$CODE/.venv/bin/python"
  else
    PY="python3"
  fi
fi
export PY
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
export WORK
