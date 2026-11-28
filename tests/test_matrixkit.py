import io
import json
import unittest
from contextlib import redirect_stdout

from matrixkit.cli import main
from matrixkit.core import (
    MatrixError,
    determinant,
    inverse,
    matmul,
    parse_matrix,
    qr_decompose,
    rank,
    solve_linear,
)


class TestMatrixKit(unittest.TestCase):
    def test_det_inv_and_matmul(self) -> None:
        a = parse_matrix("4 7; 2 6")
        self.assertAlmostEqual(determinant(a), 10.0)
        inv_a = inverse(a)
        prod = matmul(a, inv_a)
        self.assertAlmostEqual(prod[0][0], 1.0)
        self.assertAlmostEqual(prod[1][1], 1.0)
        self.assertAlmostEqual(prod[0][1], 0.0)

    def test_rank_and_singular(self) -> None:
        s = parse_matrix("1 2 3; 4 5 6; 7 8 9")
        self.assertEqual(rank(s), 2)
        self.assertAlmostEqual(determinant(s), 0.0)
        with self.assertRaises(MatrixError):
            inverse(s)

    def test_solve_and_qr(self) -> None:
        a = parse_matrix("2 1; 5 7")
        x = solve_linear(a, [11, 13])
        self.assertAlmostEqual(x[0], 64 / 9, places=6)
        self.assertAlmostEqual(x[1], -29 / 9, places=6)

        m = parse_matrix("1 1; 1 0; 0 1")
        q, r = qr_decompose(m)
        reconstructed = matmul(q, r)
        for i in range(3):
            for j in range(2):
                self.assertAlmostEqual(reconstructed[i][j], m[i][j], places=6)

    def test_cli_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--json", "info", "2 0; 0 3"])
        self.assertEqual(code, 0)
        info = json.loads(buf.getvalue())
        self.assertEqual(info["determinant"], 6.0)
        self.assertEqual(info["trace"], 5.0)
        self.assertTrue(info["symmetric"])


if __name__ == "__main__":
    unittest.main()
