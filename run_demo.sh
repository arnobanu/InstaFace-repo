#!/usr/bin/env bash
# Open the demo notebook.  "bash run_demo.sh cli" makes example edits in runs/demo instead.
set -e
cd "$(dirname "$0")"
eval "$(conda shell.bash hook)"
conda activate "${INSTAFACE_ENV:-instaface}"

if [ "$1" = "cli" ]; then
  python scripts/edit_portrait.py --source examples/source_1.png --target examples/target_smile.png \
    --mode pose exp light --out runs/demo
else
  jupyter notebook notebooks/demo_single_edit.ipynb
fi
