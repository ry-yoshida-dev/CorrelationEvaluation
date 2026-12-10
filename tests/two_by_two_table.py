"""A 2 x 2 table shared by the tests of categorical metrics.

Rows of x by columns of y: [[10, 0], [5, 5]]; chi-square without correction is 20/3.
"""

X: list[int] = [0] * 10 + [1] * 10
Y: list[int] = [0] * 15 + [1] * 5
CHI_SQUARE: float = 20 / 3
