#!/bin/sh
# Build LAA C core (gcc/clang). Failure is not fatal: the Python
# engine falls back to its NumPy path.
exec python3 "$(dirname "$0")/build_core.py" --soft "$@"
