"""Builds the bundled tinyasr library and puts it in the wheel."""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

LIBRARY = {"darwin": "libtinyasr_c.dylib", "win32": "tinyasr_c.dll"}.get(
    sys.platform, "libtinyasr_c.so"
)


class NativeLibraryHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        crate = Path(self.root) / "native"
        subprocess.run(["cargo", "build", "--release", "--locked"], cwd=crate, check=True)
        library = Path(self.root) / "livekit" / "plugins" / "tinyasr" / LIBRARY
        library.write_bytes((crate / "target" / "release" / LIBRARY).read_bytes())

        # Loaded with ctypes, so one wheel per platform serves every Python version.
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        build_data["tag"] = f"py3-none-{platform}"
        build_data["pure_python"] = False
        build_data["artifacts"].append(f"livekit/plugins/tinyasr/{LIBRARY}")
