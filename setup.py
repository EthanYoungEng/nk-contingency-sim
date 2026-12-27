"""Build the optional C++20 pybind11 kernel."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ROOT = Path(__file__).resolve().parent


def _compiler_supports_openmp() -> bool:
    if os.environ.get("NK_DISABLE_OPENMP") == "1":
        return False
    compiler = os.environ.get("CXX", "g++" if sys.platform != "win32" else "cl")
    source = "#include <omp.h>\nint main(){return omp_get_max_threads()<1;}\n"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "omp_probe.cpp"
        exe = Path(tmp) / ("omp_probe.exe" if sys.platform == "win32" else "omp_probe")
        src.write_text(source, encoding="utf-8")
        if sys.platform == "win32":
            cmd = f'{compiler} /nologo /openmp "{src}" /Fe"{exe}"'
        elif sys.platform == "darwin":
            cmd = f'{compiler} -Xpreprocessor -fopenmp -lomp "{src}" -o "{exe}"'
            if os.system(cmd + " >/dev/null 2>&1") != 0:
                cmd = f'{compiler} -fopenmp "{src}" -o "{exe}"'
        else:
            cmd = f'{compiler} -fopenmp "{src}" -o "{exe}"'
        return os.system(cmd + " >/dev/null 2>&1") == 0


def _extension() -> Pybind11Extension:
    compile_args: list[str] = []
    link_args: list[str] = []
    macros: list[tuple[str, str]] = []
    has_openmp = _compiler_supports_openmp()

    if sys.platform == "win32":
        compile_args.extend(["/O2", "/EHsc", "/std:c++20"])
        if has_openmp:
            compile_args.append("/openmp")
    else:
        compile_args.extend(["-O3", "-std=c++20"])
        if has_openmp:
            if sys.platform == "darwin":
                compile_args.extend(["-Xpreprocessor", "-fopenmp"])
                link_args.append("-lomp")
            else:
                compile_args.append("-fopenmp")
                link_args.append("-fopenmp")
    if has_openmp:
        macros.append(("NK_HAS_OPENMP", "1"))

    return Pybind11Extension(
        "nk_sim._nk_core",
        sources=["cpp/nk_core.cpp", "cpp/bindings.cpp"],
        include_dirs=["cpp"],
        cxx_std=20,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        define_macros=macros,
    )


setup(ext_modules=[_extension()], cmdclass={"build_ext": build_ext})
