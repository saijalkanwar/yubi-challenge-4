"""Voice-agent safety auditor.

The numeric libraries are limited to one thread each BEFORE they are imported anywhere else.
Our matrices are tiny and we parallelise across processes ourselves, so letting every worker
start its own BLAS/OpenMP thread pool only causes CPU oversubscription (very visible with
MKL-backed conda installs). Set the variables yourself to override.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")