#!/bin/bash
#SBATCH --job-name=tte-rl-install
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/install_%j.log
#
# One-time install of prime-rl + our mimic-action env into prime-rl's OWN uv env, on an
# H100 (arch 9.0) so FlashAttention/kernels build for the training GPU. prime-rl uses
# git submodules with SSH URLs — rewrite to HTTPS so they fetch without SSH keys.
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
PRL=/orcd/pool/007/joshinou/prime-rl
ENV_SRC=$HOME/mimic-event-stream/tte/rl/environments/mimic_action
cd "$PRL"
echo "[$(date -Is)] install on $(hostname)"

# HTTPS submodules (verifiers, renderers, research-environments; pydantic-config is HTTPS already)
git submodule set-url deps/verifiers https://github.com/PrimeIntellect-ai/verifiers.git || true
git submodule set-url deps/renderers https://github.com/PrimeIntellect-ai/renderers.git || true
git submodule set-url deps/research-environments https://github.com/PrimeIntellect-ai/research-environments.git || true
# Core deps must init; research-environments is optional (skip if private/unavailable).
git submodule update --init --recursive deps/verifiers deps/renderers deps/pydantic-config
git submodule update --init --recursive deps/research-environments || echo "WARN: research-environments not fetched (optional)"

uv sync --all-extras
# Install our environment into prime-rl's venv (editable, points at the repo copy).
uv pip install -e "$ENV_SRC"
uv run python -c "import mimic_action, verifiers; print('mimic_action + verifiers import OK')"
echo "INSTALL_OK $(date -Is)" > "$PRL/INSTALL_STATUS"
echo "[$(date -Is)] install done"
