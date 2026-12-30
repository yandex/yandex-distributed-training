"""CuTe sparse attention over document-local IDs or prepared K/V routes."""

from ._attention import sparse_attention
from ._packing import PreparedRoutes, prepare_routes

__all__ = ["PreparedRoutes", "prepare_routes", "sparse_attention"]
