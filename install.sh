#!/usr/bin/env bash
# Diffusion Wave Trainer · Linux and JupyterLab setup
# Open a terminal in the folder containing this file.
# 1. Install or update the environment with bash install.sh
#    For CUDA 13.0, use DW_CUDA=cu130 bash install.sh instead.
# 2. Verify the installation with bash start.sh --check
# 3. For Jupyter Server Proxy, run bash start.sh --jupyter --no-browser --port 7860
#    Replace /lab/ and everything after it in the JupyterLab URL with /proxy/7860/
#    On a Linux desktop, run bash start.sh to open the browser.
# You can also use the cells in JupyterLab.ipynb instead of a terminal.
# The installer creates .venv-linux/ and leaves model downloads to you.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 UV_LINK_MODE=copy
export PATH="$PWD/.deps/uv/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    mkdir -p .deps/uv/bin
    if command -v curl >/dev/null; then
        curl -fsSL https://astral.sh/uv/install.sh -o .deps/uv/install.sh
        UV_UNMANAGED_INSTALL="$PWD/.deps/uv/bin" sh .deps/uv/install.sh
    else
        python3 -m pip install --target .deps/uv 'uv>=0.9.4'
    fi
fi
backend=${DW_CUDA:-cu128}
case "$backend" in cu128|cu130) ;; *) echo 'DW_CUDA: cu128 / cu130' >&2; exit 2;; esac
echo "Diffusion Wave Trainer · Linux · PyTorch 2.10.0 · $backend"
uv venv --python 3.13 --relocatable --allow-existing .venv-linux
py=.venv-linux/bin/python
uv pip install --python "$py" --torch-backend "$backend" --reinstall-package ideogram46-trainer \
    --editable '.[web,bnb,h3]' "torch==2.10.0+$backend" "tokenizers==0.22.2"
uv pip check --python "$py"
PYTHONPATH=src "$py" -B tools/check_install.py --linux
echo 'Ready. Run bash start.sh'
