import numpy as np

# An odd 64-bit constant of the hash of FNV-1a, which spreads the bits of each column.
_HASH_MULTIPLIER = np.uint64(0x100000001B3)


def key_classes(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the first of each distinct row of a matrix, in order, and the class of each row.

    The class of a row is the place of its first equal row in the returned array.
    """
    # Sorting one hash per row is far faster than sorting whole rows. Comparing every row
    # with the first row of its hash keeps the result exact.
    _, first, inverse = np.unique(row_hashes(keys), return_index=True, return_inverse=True)
    if not np.array_equal(keys, keys[first[inverse]]):
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    place = np.empty_like(order)
    place[order] = np.arange(order.size)
    return first[order], place[inverse.reshape(-1)]


def row_hashes(keys: np.ndarray) -> np.ndarray:
    """Return one 64-bit hash per row of a matrix of unsigned integers."""
    # Unsigned integers wrap, which makes this a hash modulo 2**64.
    hashes = np.zeros(len(keys), dtype=np.uint64)
    for column in keys.T:
        hashes = (hashes ^ column) * _HASH_MULTIPLIER
        hashes ^= hashes >> np.uint64(29)
    return hashes
