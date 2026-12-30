def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    m, d = len(X), len(X[0])
    k = len(W[0])
    out = [[0.0] * k for _ in range(m)]
    for i in range(m) :
        for j in range(k) :
            for c in range(d) :
                out[i][j] += (X[i][c] * W[c][j])
            out[i][j] += b[j]
    return out
