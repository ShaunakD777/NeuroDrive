"""How many threads NumPy's matrix library uses, recorded in every run folder (L12.9, ADR-143).

NumPy hands large products and sums to a BLAS library (OpenBLAS in NumPy's wheels), which may
split them between threads. Each thread adds its share, then the shares are added. Floating-point
addition is not associative, so a different split can change the last bit of a sum. Example with
three significant digits: (1.00 + 0.004) + 0.004 = 1.00, but 1.00 + (0.004 + 0.004) = 1.01.
A run's weights are made of small products and do not move, but a sum over a whole dataset, such
as imitation's ``grad_norm``, can (task 12.6). So a run folder must say how many threads it used.

:func:`this_threads` is the record, written into ``meta.json`` as ``threads``:

- ``variables``: the three environment variables that set the count, as they were set (None if
  unset). They are read by the library when NumPy is first imported, so they are what a child
  process must be given to repeat the run;
- ``cpu_count``: the computer's logical processors (OpenBLAS's default count when none is set);
- ``blas``: each BLAS library NumPy has loaded, read with ``threadpoolctl``: its name, version,
  threading layer, the processor kernels it chose (``architecture``) and its thread count. The
  library's file path is left out: it can hold a user name;
- ``in_use``: the largest thread count among those libraries (None if none was found).

:func:`threads_setting` turns a record back into the setting a retraining needs.
"""

import os
from typing import Any

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_KEPT = ("user_api", "internal_api", "prefix", "version", "threading_layer", "architecture")


def this_threads() -> dict[str, Any]:
    """The thread record of this process (see the module docstring)."""
    import numpy  # noqa: F401  (the BLAS library is loaded with NumPy; make sure it is)
    from threadpoolctl import threadpool_info

    blas = [
        {**{k: info.get(k) for k in _KEPT}, "num_threads": info.get("num_threads")}
        for info in threadpool_info()
        if info.get("user_api") == "blas"
    ]
    counts = [b["num_threads"] for b in blas if isinstance(b["num_threads"], int)]
    return {
        "variables": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "cpu_count": os.cpu_count(),
        "blas": blas,
        "in_use": max(counts) if counts else None,
    }


def threads_setting(record: dict[str, Any] | None) -> str | None:
    """The setting that repeats a recorded run: ``"default"`` when no thread variable was set
    (the library picks its own count), the common value (e.g. ``"1"``) when all three were set
    alike, and None when there is no record or the variables were set differently."""
    if not record or not isinstance(record.get("variables"), dict):
        return None
    values = {record["variables"].get(name) for name in THREAD_VARIABLES}
    if values == {None}:
        return "default"
    if len(values) == 1:
        return values.pop()
    return None
