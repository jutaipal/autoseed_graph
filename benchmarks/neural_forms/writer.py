"""Use existing SAN readers and writers. No network-specific search primitive."""
from fractions import Fraction
from functools import lru_cache

import numpy as np

from san.hasa import (UniversalMathGraphProjector, compile_polynomial,
                      decode_written, expand_polynomial)


def recover(x, y):
    writer = UniversalMathGraphProjector(enable_smooth_residual=False)
    # y is a frozen vector from the discovery inputs. No hidden-unit access.
    def observations(points):
        if not np.array_equal(points, x):
            raise ValueError("projector requested unseen outputs")
        return y.copy()
    return writer.project_math_to_graph(observations, x, er_schedule=(1e-8,),
                                        reject_tier4_noise=True)


@lru_cache(maxsize=2500)
def write_block(weights):
    """Encode both output columns by one polynomial in four variables.

    Float32 bridge values have an exact rational representation. The probe
    variables (2,3) name distinct outputs, not additional biological neurons.
    """
    keys = ((1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1))
    a, b, c, d = q = tuple(Fraction(v) for v in weights)
    if not all(q):
        raise ValueError("expected a full 2x2 block")
    p = dict(zip(keys, q, strict=True))
    r = compile_polynomial(p, language="native")
    g = decode_written(r.code, r.language)
    if expand_polynomial(g) != p:
        raise ArithmeticError("coefficient round trip")
    rank = r.ranks[(0, 1)]
    if rank != 1 + int(a*d != b*c):
        raise ArithmeticError("rank disagrees with determinant")
    costs = {k: v.bits for k, v in r.best_by_method.items()}
    baseline = min(costs[k] for k in ("direct", "horner", "horner_content"))
    assert len(r.code) == r.chosen.bits <= baseline
    info = dict(weights=weights, rank=rank, direct=costs["direct"],
                no_splits=baseline, bits=len(r.code), method=r.chosen.method,
                code=r.code, expression=g.to_math_expression())
    if rank == 1:
        # Canonical normalization of the factor, independent of cheapest DAG.
        info["pooled"] = [str(a), str(c), str(b/a)]
        assert d == c*(b/a)
    return info, g
