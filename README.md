# matrixkit

Pure-Python linear algebra toolkit for the terminal. Parse inline matrices (`"1 2; 3 4"`), JSON arrays or CSV files and compute shape, rank, trace, determinant, Frobenius norm, RREF, inverse, multiplication, QR decomposition and `Ax = b` solutions. Zero dependencies.

## Install

```bash
pip install .
```

Or run without installing:

```bash
python3 -m matrixkit --help
```

## Usage

### Inspect matrix properties

```bash
matrixkit info "4 7; 2 6"
```

### Reduced Row Echelon Form (RREF) & Inverse

```bash
matrixkit rref "1 2 3; 4 5 6; 7 8 9"
matrixkit inv "4 7; 2 6"
```

### Multiply matrices & solve `Ax = b`

```bash
matrixkit mul "1 2; 3 4" "5 6; 7 8"
matrixkit solve "2 1; 5 7" "11 13"
```

### QR decomposition (Modified Gram-Schmidt)

```bash
matrixkit qr "1 1; 1 0; 0 1" --json
```

All matrix arguments accept inline semicolon syntax (`"1 2; 3 4"`), JSON (`"[[1,2],[3,4]]"`), or `@path/to/matrix.csv`.

## Run tests

```bash
python3 -m unittest discover -s tests
```

## License

MIT
