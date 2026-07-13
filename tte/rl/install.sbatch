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

# mooncake-transfer-engine (disaggregated multi-node KV transfer; unused single-node) is
# a core dep pinned >=0.3.10.post2, but those wheels need glibc>=2.35 and this cluster is
# glibc 2.28. Override to the newest wheel that still supports manylinux_2_17 (=2.28-ok).
# It's never imported on the single-node `rl` path, so the older version is harmless.
# prime-rl already has a `[tool.uv] override-dependencies` array — APPEND into it.
if ! grep -q "mooncake-transfer-engine==" pyproject.toml; then
  sed -i '/^override-dependencies = \[/a\    "mooncake-transfer-engine==0.3.8.post1",' pyproject.toml
fi
grep -n "mooncake-transfer-engine==" pyproject.toml || { echo "ERROR: mooncake override not applied"; exit 1; }
# Use a uv-MANAGED Python, not the system /usr/bin/python3.12 which has no dev headers
# (only python3.6 headers exist on this cluster). vLLM/Triton JIT-compiles CUDA helpers
# needing Python.h at runtime; managed python-build-standalone ships those headers.
export UV_PYTHON_PREFERENCE=only-managed
uv python install 3.12
rm -rf .venv    # recreate the venv on the managed interpreter (old one was on system py)
# Drop --all-extras (it pulls the whole benchmark-env catalogue we don't need); keep flash-attn.
uv sync --extra flash-attn --python 3.12
# Install our environment into prime-rl's venv (editable, points at the repo copy).
uv pip install -e "$ENV_SRC"
uv run python -c "import mimic_action, verifiers; print('mimic_action + verifiers import OK')"
echo "INSTALL_OK $(date -Is)" > "$PRL/INSTALL_STATUS"
echo "[$(date -Is)] install done"
