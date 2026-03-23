"""
aes_layer.py — Module 1: AES-256-CBC Encryption
=================================================
Encrypts plaintext using AES-256 in CBC mode.

Why CBC mode? (Lab 5)
  In CBC, each plaintext block is XORed with the previous ciphertext block
  before encryption. This means:
    - Identical plaintext blocks → completely different ciphertext blocks
    - The entire message is entangled — change one byte, everything after changes
  This directly implements the diffusion principle from Unit 1.

Padding:
  AES works on fixed 16-byte blocks. If the message isn't a multiple
  of 16 bytes, we pad it using PKCS7 — the padding bytes each contain
  the number of bytes added (e.g. 5 missing bytes → five 0x05 bytes).
  On decryption, we simply strip them.
"""

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend


# ── Padding helpers (PKCS7) ───────────────────────────────────────────────────

def pkcs7_pad(data: bytes, block_size: int = 16) -> bytes:
    """
    Pad data to a multiple of block_size using PKCS7.

    Example: "HELLO" (5 bytes) → "HELLO" + 11 bytes of 0x0B
    The padding value always tells you how many bytes were added.
    Even if the data is already a multiple of 16, a full padding
    block is added — this ensures unambiguous removal.
    """
    pad_len = block_size - (len(data) % block_size)
    padding = bytes([pad_len] * pad_len)
    return data + padding


def pkcs7_unpad(data: bytes) -> bytes:
    """
    Remove PKCS7 padding.
    Read the last byte — that's how many bytes to strip.
    """
    if not data:
        raise ValueError("Cannot unpad empty data.")
    pad_len = data[-1]
    if pad_len == 0 or pad_len > 16:
        raise ValueError(f"Invalid padding byte: {pad_len}")
    return data[:-pad_len]


# ── AES-256-CBC ───────────────────────────────────────────────────────────────

def aes_encrypt(plaintext: bytes, aes_key: bytes, iv: bytes) -> bytes:
    """
    Encrypt plaintext bytes using AES-256-CBC.

    Parameters
    ----------
    plaintext : raw message bytes (any length)
    aes_key   : 32-byte key from key_setup.derive_aes_key()
    iv        : 16-byte initialisation vector from key_setup.derive_iv()

    Returns
    -------
    ciphertext : bytes (length is a multiple of 16, no IV prepended)

    Note: we do NOT prepend the IV to the ciphertext here.
    The IV is stored separately (derived from password + nonce)
    and reproduced on the receiver side. This keeps the ciphertext
    blob smaller and avoids leaking structure.
    """
    if len(aes_key) != 32:
        raise ValueError(f"AES key must be 32 bytes, got {len(aes_key)}")
    if len(iv) != 16:
        raise ValueError(f"IV must be 16 bytes, got {len(iv)}")

    padded = pkcs7_pad(plaintext)
    cipher = Cipher(
        algorithms.AES(aes_key),
        modes.CBC(iv),
        backend=default_backend()
    )
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded) + encryptor.finalize()
    return ciphertext


def aes_decrypt(ciphertext: bytes, aes_key: bytes, iv: bytes) -> bytes:
    """
    Decrypt AES-256-CBC ciphertext back to plaintext bytes.

    Parameters
    ----------
    ciphertext : bytes produced by aes_encrypt()
    aes_key    : same 32-byte key used during encryption
    iv         : same 16-byte IV used during encryption

    Returns
    -------
    plaintext : original message bytes
    """
    if len(aes_key) != 32:
        raise ValueError(f"AES key must be 32 bytes, got {len(aes_key)}")
    if len(iv) != 16:
        raise ValueError(f"IV must be 16 bytes, got {len(iv)}")
    if len(ciphertext) % 16 != 0:
        raise ValueError("Ciphertext length must be a multiple of 16.")

    cipher = Cipher(
        algorithms.AES(aes_key),
        modes.CBC(iv),
        backend=default_backend()
    )
    decryptor = cipher.decryptor()
    padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()
    plaintext = pkcs7_unpad(padded_plaintext)
    return plaintext


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os

    key = os.urandom(32)
    iv  = os.urandom(16)

    message = b"Hello from AES module! This is a test message."
    print("Original  :", message)

    ct = aes_encrypt(message, key, iv)
    print("Encrypted :", ct.hex())

    pt = aes_decrypt(ct, key, iv)
    print("Decrypted :", pt)

    assert pt == message, "Encrypt/decrypt round-trip failed!"
    print("\nRound-trip check passed.")
