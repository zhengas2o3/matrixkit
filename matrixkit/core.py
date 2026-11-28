"""Core pure-Python matrix operations, Gaussian elimination, RREF and QR."""

from __future__ import annotations

import csv
import json
import math
from typing import List, Sequence, Tuple

Matrix = List[List[float]]
_EPS = 1e-10


class MatrixError(ValueError):
    """Raised on malformed, incompatible or singular matrices."""


def _validate(m: Matrix) -> Tuple[int, int]:
    if not m or not m[0]:
        raise MatrixError("Matrix must be non-empty")
    cols = len(m[0])
    for idx, row in enumerate(m):
        if len(row) != cols:
            raise MatrixError(f"Ragged matrix: row {idx} has {len(row)} cols, expected {cols}")
    return len(m), cols


def _clean_zero(v: float) -> float:
    return 0.0 if abs(v) < _EPS else v


def parse_matrix(spec: str) -> Matrix:
    """Parse inline '1 2; 3 4', JSON '[[1,2],[3,4]]', or '@file.csv/.json'."""
    text = spec.strip()
    if not text:
        raise MatrixError("Empty matrix specification")
    if text.startswith("@"):
        path = text[1:].strip()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
        except OSError as exc:
            raise MatrixError(f"Cannot read '{path}': {exc}") from exc
        if path.endswith(".json") or content.startswith("["):
            return _parse_json_matrix(content)
        rows = [
            [float(cell.strip()) for cell in row if cell.strip() != ""]
            for row in csv.reader(content.splitlines())
            if any(c.strip() for c in row)
        ]
        _validate(rows)
        return rows

    if text.startswith("["):
        return _parse_json_matrix(text)

    row_strs = [r.strip() for r in text.replace("\n", ";").split(";") if r.strip()]
    mat: Matrix = []
    for r in row_strs:
        tokens = [t for t in r.replace(",", " ").split() if t]
        try:
            mat.append([float(t) for t in tokens])
        except ValueError as exc:
            raise MatrixError(f"Invalid number in row '{r}': {exc}") from exc
    _validate(mat)
    return mat


def _parse_json_matrix(text: str) -> Matrix:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MatrixError(f"Invalid JSON matrix: {exc}") from exc
    if not isinstance(raw, list) or not raw or not all(isinstance(r, list) for r in raw):
        raise MatrixError("JSON matrix must be a non-empty list of lists")
    mat = [[float(x) for x in r] for r in raw]
    _validate(mat)
    return mat


def parse_vector(spec: str) -> List[float]:
    text = spec.strip()
    if text.startswith("["):
        raw = json.loads(text)
        if not isinstance(raw, list):
            raise MatrixError("Vector JSON must be a list")
        return [float(x) for x in raw]
    tokens = [t for t in text.replace(",", " ").replace(";", " ").split() if t]
    if not tokens:
        raise MatrixError("Empty vector")
    return [float(t) for t in tokens]


def transpose(a: Matrix) -> Matrix:
    rows, cols = _validate(a)
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    ra, ca = _validate(a)
    rb, cb = _validate(b)
    if ca != rb:
        raise MatrixError(f"Incompatible shapes for multiplication: ({ra}x{ca}) @ ({rb}x{cb})")
    return [
        [_clean_zero(sum(a[i][k] * b[k][j] for k in range(ca))) for j in range(cb)]
        for i in range(ra)
    ]


def trace(a: Matrix) -> float:
    r, c = _validate(a)
    if r != c:
        raise MatrixError(f"Trace requires a square matrix (got {r}x{c})")
    return _clean_zero(sum(a[i][i] for i in range(r)))


def frobenius_norm(a: Matrix) -> float:
    _validate(a)
    return math.sqrt(sum(v * v for row in a for v in row))


def is_symmetric(a: Matrix) -> bool:
    r, c = _validate(a)
    if r != c:
        return False
    return all(abs(a[i][j] - a[j][i]) < 1e-8 for i in range(r) for j in range(i + 1, c))


def rref(a: Matrix) -> Tuple[Matrix, List[int]]:
    """Compute Reduced Row Echelon Form with partial pivoting; returns (matrix, pivot_cols)."""
    rows, cols = _validate(a)
    m = [list(map(float, row)) for row in a]
    pivots: List[int] = []
    lead = 0
    for col in range(cols):
        if lead >= rows:
            break
        pivot_row = max(range(lead, rows), key=lambda r: abs(m[r][col]))
        if abs(m[pivot_row][col]) < _EPS:
            continue
        m[lead], m[pivot_row] = m[pivot_row], m[lead]
        piv = m[lead][col]
        m[lead] = [_clean_zero(v / piv) for v in m[lead]]
        for r in range(rows):
            if r != lead and abs(m[r][col]) >= _EPS:
                factor = m[r][col]
                m[r] = [_clean_zero(m[r][j] - factor * m[lead][j]) for j in range(cols)]
        pivots.append(col)
        lead += 1
    return m, pivots


def rank(a: Matrix) -> int:
    _, pivots = rref(a)
    return len(pivots)


def determinant(a: Matrix) -> float:
    """Compute determinant via Gaussian elimination with partial pivoting."""
    n, cols = _validate(a)
    if n != cols:
        raise MatrixError(f"Determinant requires a square matrix (got {n}x{cols})")
    m = [list(map(float, row)) for row in a]
    sign = 1.0
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(m[r][i]))
        if abs(m[piv][i]) < _EPS:
            return 0.0
        if piv != i:
            m[i], m[piv] = m[piv], m[i]
            sign = -sign
        for r in range(i + 1, n):
            factor = m[r][i] / m[i][i]
            for c in range(i, n):
                m[r][c] -= factor * m[i][c]
    det = sign
    for i in range(n):
        det *= m[i][i]
    return _clean_zero(det)


def inverse(a: Matrix) -> Matrix:
    """Compute matrix inverse via Gauss-Jordan elimination."""
    n, cols = _validate(a)
    if n != cols:
        raise MatrixError(f"Inverse requires a square matrix (got {n}x{cols})")
    aug = [list(map(float, a[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < _EPS:
            raise MatrixError("Matrix is singular and cannot be inverted")
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(n):
            if r != col and abs(aug[r][col]) >= _EPS:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[col][j] for j in range(2 * n)]
    return [[_clean_zero(row[n + j]) for j in range(n)] for row in aug]


def solve_linear(a: Matrix, b: Sequence[float]) -> List[float]:
    """Solve square linear system Ax = b with partial pivoting."""
    n, cols = _validate(a)
    if n != cols:
        raise MatrixError(f"solve requires a square matrix (got {n}x{cols})")
    if len(b) != n:
        raise MatrixError(f"Vector length ({len(b)}) does not match matrix rows ({n})")
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < _EPS:
            raise MatrixError("Linear system is singular or underdetermined")
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(col + 1, n):
            f = aug[r][col] / aug[col][col]
            for j in range(col, n + 1):
                aug[r][j] -= f * aug[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        x[i] = _clean_zero(s / aug[i][i])
    return x


def qr_decompose(a: Matrix) -> Tuple[Matrix, Matrix]:
    """Thin QR decomposition via Modified Gram-Schmidt for full-column-rank m x n (m >= n)."""
    m, n = _validate(a)
    if m < n:
        raise MatrixError(f"QR requires rows >= cols (got {m}x{n})")
    v = [[a[i][j] for i in range(m)] for j in range(n)]  # columns
    q_cols: List[List[float]] = []
    r_mat: Matrix = [[0.0] * n for _ in range(n)]

    for j in range(n):
        col = list(v[j])
        for i in range(j):
            qi = q_cols[i]
            proj = sum(qi[k] * col[k] for k in range(m))
            r_mat[i][j] = _clean_zero(proj)
            col = [col[k] - proj * qi[k] for k in range(m)]
        norm = math.sqrt(sum(x * x for x in col))
        if norm < _EPS:
            raise MatrixError("Columns are linearly dependent; QR decomposition failed")
        r_mat[j][j] = _clean_zero(norm)
        q_cols.append([_clean_zero(x / norm) for x in col])

    q_mat = [[q_cols[j][i] for j in range(n)] for i in range(m)]
    return q_mat, r_mat


def format_matrix(a: Matrix, *, precision: int = 4) -> str:
    def _f(v: float) -> str:
        c = _clean_zero(v)
        if abs(c - round(c)) < 1e-9:
            return str(int(round(c)))
        return f"{c:.{precision}f}".rstrip("0").rstrip(".")

    cells = [[_f(v) for v in row] for row in a]
    cols = len(cells[0])
    widths = [max(len(cells[r][c]) for r in range(len(cells))) for c in range(cols)]
    return "\n".join(
        "[ " + "  ".join(cells[r][c].rjust(widths[c]) for c in range(cols)) + " ]"
        for r in range(len(cells))
    )
