"""Load the xgrammar bindings."""

import os
import sys
from pathlib import Path

from tvm_ffi import load_module
from tvm_ffi.libinfo import load_lib_module


def _load_package_native(package_paths):
    names = {
        "win32": ("xgrammar_bindings.dll",),
        "darwin": ("libxgrammar_bindings.dylib", "libxgrammar_bindings.so"),
    }.get(sys.platform, ("libxgrammar_bindings.so",))
    # An older installed wheel's RECORD can take precedence over extra_lib_paths.
    # Python and native bindings must come from the same versioned package root.
    for directory in package_paths:
        for name in names:
            path = directory / name
            if path.is_file():
                if sys.platform == "win32":
                    with os.add_dll_directory(str(directory.resolve())):
                        return load_module(path.resolve(), keep_module_alive=True)
                return load_module(path.resolve(), keep_module_alive=True)
    return load_lib_module("xgrammar", "xgrammar_bindings", extra_lib_paths=package_paths)


if os.environ.get("XGRAMMAR_BUILD_DOCS") == "1":
    # During documentation builds, skip loading the native library.
    LIB = None
else:
    package = sys.modules[__package__ or "xgrammar"]
    package_paths = [Path(path) for path in getattr(package, "__path__", ())]
    LIB = _load_package_native(package_paths)
