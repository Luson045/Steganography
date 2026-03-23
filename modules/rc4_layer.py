"""
rc4_layer.py — Module 2: RC4 XOR Confusion Layer
==================================================
Applies a second confusion pass on top of AES ciphertext using RC4.

Why RC4 on top of AES? (Lab 5)
  AES ciphertext already looks like random noise — but its statistical
  properties are tied to the AES algorithm. An advanced analyst who
  *knows* AES was used can apply AES-specific detection techniques.
  RC4 scrambles the byte values again using a completely different
  algorithm, so the output has no fingerprint of either cipher alone.

  Think of it as: AES locks the message, RC4 disguises the lock.

Why XOR?
  RC4 generates a keystream — a sequence of pseudo-random bytes.
  XORing the ciphertext with this keystream is fast, reversible,
  and introduces byte-level confusion (Unit 1: confusion principle).
  XOR is its own inverse: encrypt = decrypt (same operation both ways).

RC4 Algorithm (Key Scheduling + Pseudo-Random Generation):
  1. KSA  — Key Scheduling Algorithm: initialise S-box using the key
  2. PRGA — Pseudo-Random Generation Algorithm: generate keystream bytes
"""


def _ksa(key: bytes) -> list:
    """
    RC4 Key Scheduling Algorithm.
    Produces a permuted S-box (256-element list) from the key.

    The S-box starts as [0, 1, 2, ..., 255].
    We then swap elements based on the key bytes, producing a
    key-dependent permutation that drives the keystream generation.
    """
    key_len = len(key)
    S = list(range(256))           # S = [0, 1, 2, ..., 255]
    j = 0
    for i in range(256):
        j = (j + S[i] + key[i % key_len]) % 256
        S[i], S[j] = S[j], S[i]   # swap
    return S


def _prga(S: list, length: int) -> bytes:
    """
    RC4 Pseudo-Random Generation Algorithm.
    Generates `length` keystream bytes from the permuted S-box.

    Each call advances the internal state — the keystream is a
    continuous stream, not repeated blocks.
    """
    i = 0
    j = 0
    keystream = []
    for _ in range(length):
        i = (i + 1) % 256
        j = (j + S[i]) % 256
        S[i], S[j] = S[j], S[i]   # swap
        k = S[(S[i] + S[j]) % 256]
        keystream.append(k)
    return bytes(keystream)


def rc4_keystream(key: bytes, length: int) -> bytes:
    """
    Public interface: generate `length` bytes of RC4 keystream from key.

    Parameters
    ----------
    key    : any-length bytes (we use stego_seed from key_setup)
    length : number of keystream bytes needed (= length of data to XOR)

    Returns
    -------
    keystream : bytes of length `length`
    """
    S = _ksa(key)
    return _prga(S, length)


def rc4_xor(data: bytes, key: bytes) -> bytes:
    """
    XOR data with RC4 keystream derived from key.

    This is both the encrypt AND decrypt function — XOR is symmetric:
      encrypt: ciphertext  = data XOR keystream
      decrypt: plaintext   = ciphertext XOR keystream  (same operation)

    Parameters
    ----------
    data : bytes to encrypt or decrypt
    key  : key bytes (use stego_seed for separation from AES key)

    Returns
    -------
    result : XOR'd bytes, same length as input
    """
    keystream = rc4_keystream(key, len(data))
    result = bytes(a ^ b for a, b in zip(data, keystream))
    return result


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    key  = b'this_is_the_stego_seed_32_bytes!'
    data = b'AES ciphertext would go here, looks like noise already.'

    print("Original  :", data.hex())

    scrambled = rc4_xor(data, key)
    print("RC4 XOR'd :", scrambled.hex())

    recovered = rc4_xor(scrambled, key)
    print("Recovered :", recovered)

    assert recovered == data, "RC4 round-trip failed!"
    print("\nRound-trip check passed.")
