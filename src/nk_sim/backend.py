"""Backend selection for the Python/NumPy reference solver and the C++20 kernel."""

from __future__ import annotations

from typing import Literal

BackendName = Literal["auto", "python", "cpp"]
ResolvedBackend = Literal["python", "cpp"]


def cpp_available() -> bool:
    try:
        from nk_sim import _nk_core  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_backend(backend: str = "auto") -> ResolvedBackend:
    if backend not in {"auto", "python", "cpp"}:
        raise ValueError("backend must be 'auto', 'python', or 'cpp'")
    if backend == "python":
        return "python"
    if backend == "cpp":
        if not cpp_available():
            raise ValueError(
                "C++ backend is not available. Install with a C++20 compiler: "
                'pip install -e ".[dev]"'
            )
        return "cpp"
    return "cpp" if cpp_available() else "python"


def backend_info() -> dict[str, object]:
    info: dict[str, object] = {
        "cpp_available": cpp_available(),
        "default_backend": resolve_backend("auto"),
        "openmp_enabled": False,
    }
    if cpp_available():
        from nk_sim import _nk_core

        info["openmp_enabled"] = bool(_nk_core.openmp_enabled())
    return info
