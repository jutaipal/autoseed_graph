# Builds src/fastmotifs.c into autoseed_graph/_fastlib (a plain shared library loaded with ctypes,
# as in motifscan). Tries OpenMP first, then a serial build (identical results). If no C compiler
# works, the package still installs: autoseed_graph.fastmotifs is then unavailable and the
# pure-Python functions in autoseed_graph.graph_motifs are used.
import os
import shutil
import sys
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class OptionalOpenMPBuild(build_ext):
    def get_export_symbols(self, ext):
        # Plain ctypes shared library: does not define PyInit__fastlib (macOS/Windows linkers
        # reject exporting a nonexistent PyInit_ symbol).
        return []

    def build_extension(self, ext):
        base_c, base_l = list(ext.extra_compile_args), list(ext.extra_link_args)
        attempts = [
            ("OpenMP", ["-fopenmp"], ["-fopenmp"]),
            ("serial", [], []),
        ]
        # On macOS with Homebrew libomp, also try Apple Clang's -Xpreprocessor -fopenmp
        if sys.platform == "darwin":
            for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                if os.path.isdir(os.path.join(prefix, "include")):
                    attempts.insert(
                        0,
                        (
                            "macOS libomp",
                            ["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include"],
                            [f"-L{prefix}/lib", "-lomp"],
                        ),
                    )
                    break

        last_err = None
        for label, cflags, lflags in attempts:
            ext.extra_compile_args = base_c + cflags
            ext.extra_link_args = base_l + lflags
            # Clean temp build dir between attempts so a partial object file from a failed
            # OpenMP attempt is never reused by the serial fallback.
            if self.build_temp and os.path.isdir(self.build_temp):
                shutil.rmtree(self.build_temp, ignore_errors=True)
            self.force = True
            try:
                super().build_extension(ext)
                print(f"autoseed_graph: C core built ({label})")
                return
            except Exception as e:
                last_err = e
                print(f"autoseed_graph: C build ({label}) failed: {e}", file=sys.stderr)

        if os.environ.get("AUTOSEED_REQUIRE_C"):
            raise RuntimeError(f"autoseed_graph C core failed to build: {last_err}") from last_err
        print("autoseed_graph: C core not built; pure-Python functions only", file=sys.stderr)


setup(
    ext_modules=[Extension("autoseed_graph._fastlib", sources=["src/fastmotifs.c"],
                           extra_compile_args=["-O3"], extra_link_args=[])],
    cmdclass={"build_ext": OptionalOpenMPBuild},
)
