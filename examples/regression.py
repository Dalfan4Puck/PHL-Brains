"""A small multi-output ridge fit, keeping the training examples dependency-free."""

def fit(rows, penalty):
    gram = []
    for x, y in rows:
        if not gram:
            size = len(x)
            cols = size + len(y)
            gram = [[penalty * (j == i) for j in range(cols)] for i in range(size)]
        if len(x) != size or len(x)+len(y) != cols:
            raise ValueError("All samples must have the same width.")
        values = (*x, *y)
        for i, a in enumerate(x):
            if a:
                row = gram[i]
                for j in range(i, cols):
                    row[j] += a * values[j]
    if not gram or penalty <= 0:
        raise ValueError("Supply examples and a positive regularizer.")
    for i, row in enumerate(gram):
        for j in range(i):
            row[j] = gram[j][i]
    for i in range(size):
        pivot = gram[i][i]
        gram[i] = [v / pivot for v in gram[i]]
        for j in range(size):
            if i != j:
                factor = gram[j][i]
                gram[j] = [a - factor*b for a, b in zip(gram[j], gram[i])]
    return tuple(tuple(round(row[j], 7) for row in gram) for j in range(size, cols))
