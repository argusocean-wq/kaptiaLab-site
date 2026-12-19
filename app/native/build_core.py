"""Build LAA's C core with whatever compiler is present.

MSVC/MinGW on Windows, gcc/clang elsewhere; OpenMP and -march=native
are dropped step by step if rejected. Output: app/native/build/.
Failure is never fatal (engine falls back to NumPy); --soft always
exits 0 for the installer.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "laa_core.c"


def library_name() -> str:
    system = platform.system()
    if system == "Windows":
        return "laa_core.dll"
    if system == "Darwin":
        return "liblaa_core.dylib"
    return "liblaa_core.so"


def _compiler_candidates() -> list[str]:
    env_cc = os.environ.get("CC", "").strip()
    candidates = [env_cc] if env_cc else []
    if platform.system() == "Windows":
        candidates += ["cl", "gcc", "clang", "x86_64-w64-mingw32-gcc"]
    else:
        candidates += ["gcc", "clang", "cc"]
    found = []
    for name in candidates:
        path = shutil.which(name)
        if path and path not in found:
            found.append(path)
    return found


def _attempts(compiler: str, output: Path) -> list[list[str]]:
    name = Path(compiler).name.lower()
    if name in ("cl", "cl.exe"):  # MSVC
        base = [compiler, "/nologo", "/O2", "/LD", str(SOURCE),
                f"/Fe:{output}"]
        return [base[:3] + ["/openmp"] + base[3:], base]
    shared = ["-shared", "-fPIC"] if platform.system() != "Windows" \
        else ["-shared"]
    if platform.system() == "Darwin":
        shared = ["-dynamiclib"]
    base = [compiler, "-O3", "-std=c11", *shared, str(SOURCE),
            "-o", str(output), "-lm"]
    attempts = []
    if platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64"):
        attempts.append(base[:2] + ["-march=native", "-fopenmp"] + base[2:])
    attempts.append(base[:2] + ["-fopenmp"] + base[2:])
    attempts.append(base)
    return attempts


def build(output_dir: Path | None = None) -> dict:
    """Compile the core; returns a report dict, never raises."""
    output_dir = Path(output_dir) if output_dir else HERE / "build"
    output = output_dir / library_name()
    report: dict = {"ok": False, "library": str(output),
                    "compiler": None, "openmp": False, "reason": ""}
    compilers = _compiler_candidates()
    if not compilers:
        report["reason"] = ("找不到 C 編譯器（MSVC/MinGW/gcc/clang），"
                            "C 核心未建置，引擎將使用 Python 路徑。")
        return report
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        report["reason"] = f"無法建立建置目錄：{exc}"
        return report
    errors = []
    for compiler in compilers:
        for command in _attempts(compiler, output):
            try:
                proc = subprocess.run(
                    command, capture_output=True, text=True, timeout=300,
                    cwd=str(output_dir))
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f"{compiler}: {exc}")
                continue
            if proc.returncode != 0 or not output.is_file():
                errors.append((proc.stderr or proc.stdout or "").strip()[-400:])
                continue
            # Verify the artifact actually loads and answers.
            try:
                lib = ctypes.CDLL(str(output))
                version = int(lib.laa_core_version())
                openmp = bool(lib.laa_core_openmp())
            except Exception as exc:  # built but unloadable: try next flags
                errors.append(f"載入驗證失敗：{exc}")
                continue
            report.update(ok=True, compiler=compiler, openmp=openmp,
                          version=version,
                          reason=f"C 核心已建置（{Path(compiler).name}"
                                 f"{'＋OpenMP' if openmp else ''}）。")
            return report
    report["reason"] = ("C 核心建置失敗，引擎將使用 Python 路徑。"
                        + ("；".join(e for e in errors if e))[:600])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soft", action="store_true",
                        help="always exit 0 (installer mode)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output directory (default app/native/build)")
    args = parser.parse_args(argv)
    report = build(args.output)
    print(report["reason"])
    if report["ok"]:
        print(report["library"])
    return 0 if (report["ok"] or args.soft) else 1


if __name__ == "__main__":
    sys.exit(main())
