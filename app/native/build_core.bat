@echo off
rem Build LAA C core (MSVC or MinGW). Failure is not fatal: the
rem Python engine falls back to its NumPy path.
python "%~dp0build_core.py" --soft %*
