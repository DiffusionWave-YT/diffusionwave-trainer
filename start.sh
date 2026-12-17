#!/usr/bin/env bash
# Diffusion Wave Trainer · Start on Linux and JupyterLab
# Open a terminal in the project folder. Run bash install.sh before the first launch.
# Check the environment with bash start.sh --check
# On a Linux desktop, run bash start.sh and open http://127.0.0.1:7860/
# For Jupyter Server Proxy, run bash start.sh --jupyter --no-browser --port 7860
# Keep the JupyterLab URL prefix and replace /lab/ and everything after it with /proxy/7860/
# If your provider offers an HTTPS endpoint, open JupyterLab.ipynb and set modo = "puerto".
# Keep the terminal open. When all jobs finish, press Ctrl+C to stop the server.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONHOME
export PYTHONPATH=src PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
py=.venv-linux/bin/python
if [[ ! -x "$py" ]] || ! "$py" -B tools/check_install.py --linux --quick; then
    bash install.sh
fi
exec "$py" -B -m trainer_app.server "$@"
