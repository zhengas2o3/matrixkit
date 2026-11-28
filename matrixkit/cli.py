"""Command-line interface for matrixkit."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .core import (
    MatrixError,
    determinant,
    format_matrix,
    frobenius_norm,
    inverse,
    is_symmetric,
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matrixkit",
        description="Pure-Python linear algebra CLI.",
    )
    parser.add_argument("--version", action="version", version=f"matrixkit {__version__}")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument("-p", "--precision", type=int, default=4, help="Decimal precision (default: 4)")

    sub = parser.add_subparsers(dest="command", required=True)

    for cmd, desc in (
        ("info", "Inspect matrix shape, rank, norm, trace, determinant and symmetry"),
        ("rref", "Compute Reduced Row Echelon Form"),
        ("inv", "Compute matrix inverse"),
        ("transpose", "Compute matrix transpose"),
        ("qr", "Compute thin QR decomposition"),
    ):
        sp = sub.add_parser(cmd, help=desc)
        sp.add_argument("matrix", help="Inline '1 2; 3 4', JSON, or @file.csv")

    p_mul = sub.add_parser("mul", help="Multiply two matrices A @ B")
    p_mul.add_argument("a", help="Left matrix A")
    p_mul.add_argument("b", help="Right matrix B")

    p_sol = sub.add_parser("solve", help="Solve linear system Ax = b")
    p_sol.add_argument("a", help="Square coefficient matrix A")
    p_sol.add_argument("b", help="Right-hand side vector b (e.g. '11 13')")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "info":
            a = parse_matrix(args.matrix)
            rows, cols = len(a), len(a[0])
            square = rows == cols
            info = {
                "shape": [rows, cols],
                "square": square,
                "rank": rank(a),
                "frobenius_norm": round(frobenius_norm(a), args.precision),
            }
            if square:
                info["trace"] = trace(a)
                info["determinant"] = determinant(a)
                info["symmetric"] = is_symmetric(a)
                info["invertible"] = abs(float(info["determinant"])) > 1e-10
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                for k, v in info.items():
                    print(f"{k:16s} {v}")
            return 0

        if args.command == "rref":
            mat, pivots = rref(parse_matrix(args.matrix))
            if args.json:
                print(json.dumps({"rref": mat, "pivot_columns": pivots, "rank": len(pivots)}, indent=2))
            else:
                print(format_matrix(mat, precision=args.precision))
                print(f"rank={len(pivots)}  pivots={pivots}")
            return 0

        if args.command == "inv":
            res = inverse(parse_matrix(args.matrix))
            if args.json:
                print(json.dumps({"inverse": res}, indent=2))
            else:
                print(format_matrix(res, precision=args.precision))
            return 0

        if args.command == "transpose":
            res = transpose(parse_matrix(args.matrix))
            if args.json:
                print(json.dumps({"transpose": res}, indent=2))
            else:
                print(format_matrix(res, precision=args.precision))
            return 0

        if args.command == "qr":
            q, r = qr_decompose(parse_matrix(args.matrix))
            if args.json:
                print(json.dumps({"Q": q, "R": r}, indent=2))
            else:
                print("Q =")
                print(format_matrix(q, precision=args.precision))
                print("R =")
                print(format_matrix(r, precision=args.precision))
            return 0

        if args.command == "mul":
            res = matmul(parse_matrix(args.a), parse_matrix(args.b))
            if args.json:
                print(json.dumps({"product": res}, indent=2))
            else:
                print(format_matrix(res, precision=args.precision))
            return 0

        if args.command == "solve":
            x = solve_linear(parse_matrix(args.a), parse_vector(args.b))
            if args.json:
                print(json.dumps({"x": x}, indent=2))
            else:
                print(format_matrix([[v] for v in x], precision=args.precision))
            return 0

    except MatrixError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
