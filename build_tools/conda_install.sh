#!/bin/bash
# Create or update the editable development environment. Override its name with ENV_NAME.
# From the repository root, run: bash build_tools/conda_install.sh
set -eo pipefail

ENV_NAME="${ENV_NAME:-py-chargemol-dev}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda is required; install it or use 'python -m pip install .' instead." >&2
    exit 1
fi

echo "=== Initializing Conda Environment ==="
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env update -n "${ENV_NAME}" -f "${SCRIPT_DIR}/environment-dev.yml"
conda activate "${ENV_NAME}"

echo "=== Verifying Installation ==="
cd "${REPO_DIR}"
python -c "import py_chargemol"
py-chargemol --version
echo "py-chargemol: OK"

echo "=== Install Complete! ==="
echo "Activate with: conda activate ${ENV_NAME}"
echo "Then run the checks with: prek run --all-files && mypy && pytest --cov"
