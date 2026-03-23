"""
key_setup.py — Module 0: Key Setup
===================================
Derives two independent secrets from two separate passwords:
  - AES key        : used for encryption (enc_password)
  - Stego seed     : used for expansion box generation (stego_password + image dims + nonce)

Why two passwords?
  Cracking one secret does NOT compromise the other.
  An attacker who breaks AES still can't find which pixels hold the message.
  An attacker who finds the pixel map still only gets AES ciphertext.
"""

import hashlib
import secrets


def generate_nonce() -> bytes:
    """
    Generate 8 cryptographically random bytes.
    This is NOT a secret — it gets stored in the image metadata.
    Its only job is to ensure the same two passwords never produce
    the same expansion box twice (even on the same image).
    """
    return secrets.token_bytes(8)


def derive_aes_key(enc_password: str) -> bytes:
    """
    Derive a 32-byte AES-256 key from the encryption password.

    Method: SHA-256( enc_password )
    Output: 32 bytes — exactly the right size for AES-256.

    Why SHA-256 and not the raw password?
      Passwords have variable length and low entropy distribution.
      SHA-256 gives us a fixed 32-byte output with uniform bit distribution
      regardless of what the user typed.
    """
    key = hashlib.sha256(enc_password.encode('utf-8')).digest()
    return key


def derive_stego_seed(stego_password: str,
                      image_width: int,
                      image_height: int,
                      nonce: bytes) -> bytes:
    """
    Derive a 32-byte seed for the expansion box from:
      - stego_password : separate from enc_password
      - image_width    : binds the box to this specific image
      - image_height   : same
      - nonce          : ensures uniqueness across sessions

    Method: SHA-256( stego_password ‖ W ‖ H ‖ nonce )
    The ‖ symbol means concatenation — we join them with a separator
    to avoid collisions like W=12,H=34 vs W=1,H=234.

    Why include image dimensions?
      The expansion box generated for a 1920×1080 image is completely
      useless against a 800×600 image, even with the same password.
    """
    # Build a single combined input string, with | separators to avoid
    # ambiguous concatenation (e.g. "12|34" != "1|234")
    combined = (
        stego_password.encode('utf-8') +
        b'|' +
        str(image_width).encode() +
        b'x' +
        str(image_height).encode() +
        b'|' +
        nonce
    )
    seed = hashlib.sha256(combined).digest()
    return seed


def derive_iv(enc_password: str, nonce: bytes) -> bytes:
    """
    Derive the AES Initialisation Vector (IV).
    IV must be 16 bytes for AES-CBC.

    We derive it from enc_password + nonce so it is:
      - Deterministic (receiver can recompute it)
      - Different every session (nonce changes each time)
      - Never reused with the same key (nonce guarantees this)

    Method: first 16 bytes of SHA-256( enc_password ‖ nonce )
    """
    combined = enc_password.encode('utf-8') + b'|iv|' + nonce
    iv = hashlib.sha256(combined).digest()[:16]
    return iv


def setup_keys(enc_password: str,
               stego_password: str,
               image_width: int,
               image_height: int,
               nonce: bytes = None) -> dict:
    """
    Master setup function — call this once at the start of encode/decode.

    Returns a dict with all derived values so modules downstream
    never have to touch raw passwords again.

    Parameters
    ----------
    enc_password   : password for AES encryption
    stego_password : password for expansion box (should be different!)
    image_width    : cover image width in pixels
    image_height   : cover image height in pixels
    nonce          : 8-byte random value; if None, a fresh one is generated
                     (pass the stored nonce when decoding)

    Returns
    -------
    {
        'aes_key'     : bytes (32),
        'stego_seed'  : bytes (32),
        'iv'          : bytes (16),
        'nonce'       : bytes (8),
    }
    """
    if nonce is None:
        nonce = generate_nonce()

    return {
        'aes_key':    derive_aes_key(enc_password),
        'stego_seed': derive_stego_seed(stego_password, image_width, image_height, nonce),
        'iv':         derive_iv(enc_password, nonce),
        'nonce':      nonce,
    }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    keys = setup_keys(
        enc_password='hello_secret',
        stego_password='different_password',
        image_width=1920,
        image_height=1080
    )
    print("AES key    :", keys['aes_key'].hex())
    print("Stego seed :", keys['stego_seed'].hex())
    print("IV         :", keys['iv'].hex())
    print("Nonce      :", keys['nonce'].hex())

    # Verify: same nonce → same keys (receiver can reproduce)
    keys2 = setup_keys('hello_secret', 'different_password', 1920, 1080,
                       nonce=keys['nonce'])
    assert keys2['aes_key'] == keys['aes_key'], "AES key mismatch!"
    assert keys2['stego_seed'] == keys['stego_seed'], "Stego seed mismatch!"
    print("\nReproducibility check passed.")
