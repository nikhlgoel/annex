"""Drop-in facades, so code written for another vector library runs on ANNEX by changing one import.

    from annex.compat import hnswlib      # instead of: import hnswlib
    from annex.compat import faiss        # instead of: import faiss

The facades cover the calls an application normally makes (build, add, query, delete, save, load) and give the
same shapes, dtypes and distance conventions as the library they stand in for. Underneath, the data is an ANNEX
collection, so it is also transactional, filterable, erasable and certifiable (``index.collection`` is the real
collection). What is not covered is listed in each module's docstring; an unsupported call raises
``NotImplementedError`` instead of doing something different.
"""

from . import faiss, hnswlib

__all__ = ["faiss", "hnswlib"]
