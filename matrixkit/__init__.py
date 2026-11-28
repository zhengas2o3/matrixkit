"""Zero-dependency pure-Python linear algebra toolkit."""

from .core import (
    Matrix,
    MatrixError,
    determinant,
    format_matrix,
    frobenius_norm,
    inverse,
    matmul,
    parse_matrix,
    parse_vector,
    qr_decompose,
    rank,
    rref,
    solve_linear,
    trace,
    transpose,
)

__all__ = [
    "Matrix",
    "MatrixError",
    "determinant",
    "format_matrix",
    "frobenius_norm",
    "inverse",
    "matmul",
    "parse_matrix",
    "parse_vector",
    "qr_decompose",
    "rank",
    "rref",
    "solve_linear",
    "trace",
    "transpose",
]
__version__ = "0.1.0"
