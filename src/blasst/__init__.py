"""BLASST line-noise removal for EEG and other biomedical signals.

Python port of BLASST Standalone v1.0.0, the EEGLAB plugin by Makoto
Miyakoshi, which is adapted from Kenneth R. Ball's 2015 BLASST MATLAB code
(Apache-2.0).

Quick start
-----------
    from blasst import blasst
    clean, removed, report = blasst(data, srate, line_frequencies=60)

``data`` is channels x samples (or channels x samples x trials).

References
----------
Ball, Hairston, Franaszczuk & Robbins (2017). BLASST: Band Limited Atomic
Sampling With Spectral Tuning With Applications to Utility Line Noise
Filtering. IEEE Trans Biomed Eng 64(9), 2276-2287.
DOI: 10.1109/TBME.2016.2632119
Maruyama, Yoshimura, Pedapati, Erickson, Ball, Robbins & Miyakoshi (2026).
Comparing line-noise removal algorithms for EEG data processing. Cortex.
DOI: 10.1016/j.cortex.2026.11.005

SPDX-License-Identifier: Apache-2.0
"""
__version__ = "1.0.0"

from ._core import blasst, boundary_cuts_from_latencies, clear_cache, set_cache_limit
from ._mne import apply_to_mne_raw

__all__ = [
    "blasst",
    "apply_to_mne_raw",
    "boundary_cuts_from_latencies",
    "clear_cache",
    "set_cache_limit",
    "__version__",
]
