"""
transposition_layer.py — Module 3: Byte-Level Transposition (Diffusion)
=========================================================================
Shuffles the byte order of the ciphertext using a key-derived permutation.

Why transposition? (Lab 2 + Unit 1: Diffusion)
  After AES + RC4, the byte *values* are well scrambled (confusion).
  Transposition scrambles the byte *positions* (diffusion).

  Diffusion means: a single change in the input spreads its effect
  across many positions in the output. By shuffling positions,
  any local statistical pattern in the bitstream is spread globally.

  An analyst looking at "where are the message bits inside the image"
  now faces a doubly-scattered problem: the values AND positions
  are both non-sequential.

How it works:
  1. Generate a permutation of indices [0, 1, 2, ..., N-1]
     using the stego_seed as a deterministic seed for shuffling.
  2. Rearrange bytes according to this permutation.
  3. Reverse: apply the inverse permutation on decryption.

This is exactly the columnar transposition cipher from Lab 2,
applied at byte level rather than character level.
"""

import random


def _build_permutation(seed: bytes, length: int) -> list:
    """
    Build a deterministic permutation of [0, 1, ..., length-1]
    seeded by the given bytes.

    Uses Python's built-in random.shuffle() seeded from our
    stego_seed integer — completely reproducible on both sides.

    Parameters
    ----------
    seed   : bytes (stego_seed from key_setup)
    length : number of elements to permute

    Returns
    -------
    perm : list of ints — perm[i] = "byte at new position i came from old position perm[i]"
    """
    # Convert seed bytes to a single large integer for seeding RNG
    seed_int = int.from_bytes(seed, byteorder='big')
    rng = random.Random(seed_int)

    perm = list(range(length))
    rng.shuffle(perm)
    return perm


def _invert_permutation(perm: list) -> list:
    """
    Compute the inverse of a permutation.

    If perm says "position i gets byte from old position perm[i]",
    then the inverse says "old position j goes to new position inv[j]".

    We need this to reverse the transposition during decoding.
    """
    inv = [0] * len(perm)
    for new_pos, old_pos in enumerate(perm):
        inv[old_pos] = new_pos
    return inv


def transpose_encrypt(data: bytes, stego_seed: bytes) -> bytes:
    """
    Shuffle bytes of data using a permutation derived from stego_seed.

    Parameters
    ----------
    data       : bytes after AES + RC4 (the combined ciphertext)
    stego_seed : 32-byte seed from key_setup.derive_stego_seed()

    Returns
    -------
    shuffled : bytes — same length, positions rearranged
    """
    if len(data) == 0:
        return data

    perm = _build_permutation(stego_seed, len(data))
    result = bytearray(len(data))

    # result[new_pos] = data[old_pos]
    for new_pos, old_pos in enumerate(perm):
        result[new_pos] = data[old_pos]

    return bytes(result)


def transpose_decrypt(data: bytes, stego_seed: bytes) -> bytes:
    """
    Reverse the transposition — restore original byte order.

    Parameters
    ----------
    data       : shuffled bytes from transpose_encrypt()
    stego_seed : same 32-byte seed used during encryption

    Returns
    -------
    original : bytes in their original order
    """
    if len(data) == 0:
        return data

    perm = _build_permutation(stego_seed, len(data))
    inv  = _invert_permutation(perm)
    result = bytearray(len(data))

    for new_pos, old_pos in enumerate(inv):
        result[new_pos] = data[old_pos]

    return bytes(result)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os

    seed = os.urandom(32)
    data = bytes(range(256))   # 256 bytes: 0x00, 0x01, ..., 0xFF

    print("Original  :", data[:20].hex(), "...")

    shuffled = transpose_encrypt(data, seed)
    print("Shuffled  :", shuffled[:20].hex(), "...")

    restored = transpose_decrypt(shuffled, seed)
    print("Restored  :", restored[:20].hex(), "...")

    assert restored == data, "Transposition round-trip failed!"
    print("\nRound-trip check passed.")

    # Demonstrate diffusion: single byte change → many positions affected
    data2 = bytearray(data)
    data2[0] ^= 0xFF           # flip one byte
    shuffled2 = transpose_encrypt(bytes(data2), seed)
    diff_count = sum(a != b for a, b in zip(shuffled, shuffled2))
    print(f"\nDiffusion test: 1 byte changed → {diff_count} position(s) affected in output.")
