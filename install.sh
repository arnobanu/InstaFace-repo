#!/usr/bin/env bash
# One-step setup: conda environment + all model files.  Usage: bash install.sh
set -e
cd "$(dirname "$0")"
ENV_NAME="${INSTAFACE_ENV:-instaface}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found. Install Miniforge first: https://github.com/conda-forge/miniforge#install"
  exit 1
fi
eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "==> updating conda env '$ENV_NAME'"
  conda env update -n "$ENV_NAME" -f env.yml
else
  echo "==> creating conda env '$ENV_NAME' (10-15 min)"
  conda env create -n "$ENV_NAME" -f env.yml
fi
conda activate "$ENV_NAME"
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python (instaface)" >/dev/null

python scripts/download_models.py "$@"
echo
echo "All set. Start the demo with:  bash run_demo.sh"
