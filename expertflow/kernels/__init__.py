"""Device kernels for V2 dispatch. Triton when available, with pure-torch fallbacks computing the
same integers (see expertflow/v2/core.py for the NumPy reference)."""
from .dispatch_kernels import FusedDispatch, triton_available  # noqa: F401
