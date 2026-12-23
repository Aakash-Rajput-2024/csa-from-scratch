#!/usr/bin/env bash
# Run in the first Colab cell, after you clone the repo and cd into it:
#   !bash scripts/colab_setup.sh
# Colab deletes installed programs when the session ends, so run it every session.
set -e
apt-get update -qq
apt-get install -y -qq nsight-compute-2025.3.1 nsight-systems-2025.3.2
pip install -q ninja
nvidia-smi --query-gpu=name,compute_cap --format=csv
echo "ncu : /usr/local/cuda-13.0/bin/ncu"
echo "nsys: /opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nsys"
# If a package name is not found, run: apt-cache search nsight   and use the versions it lists.
