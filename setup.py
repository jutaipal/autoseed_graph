# Builds src/fastmotifs.c into autoseed_graph/_fastlib (a plain shared library loaded with ctypes,
# as in motifscan). Tries OpenMP first, then a serial build (identical results). If no C compiler
# works, the package still installs: autoseed_graph.fastmotifs is then unavailable and the
# pure-Python functions in autoseed_graph.graph_motifs are used.
import sys
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class OptionalOpenMPBuild(build_ext):
    def build_extension(self, ext):
        base_c, base_l = list(ext.extra_compile_args), list(ext.extra_link_args)
        for omp in (True, False):
            ext.extra_compile_args = base_c + (["-fopenmp"] if omp else [])
            ext.extra_link_args = base_l + (["-fopenmp"] if omp else [])
            try:
                super().build_extension(ext)
                print(f"autoseed_graph: C core built {'with' if omp else 'without'} OpenMP")
                return
            except Exception as e:  # compiler or OpenMP missing
                print(f"autoseed_graph: C build {'with OpenMP ' if omp else ''}failed ({e})", file=sys.stderr)
        print("autoseed_graph: C core not built; pure-Python functions only", file=sys.stderr)


setup(
    ext_modules=[Extension("autoseed_graph._fastlib", sources=["src/fastmotifs.c"],
                           extra_compile_args=["-O3"], extra_link_args=[])],
    cmdclass={"build_ext": OptionalOpenMPBuild},
)
