"""
decode.py — Main Decoder
=========================
Extracts and decrypts the hidden message from a stego image.

Reverse pipeline (exact inverse of encode.py):
  stego image
    → read nonce from PNG metadata
    → [Module 0] Regenerate same keys (deterministic from passwords + nonce)
    → [Module 4] Regenerate same expansion box → extract bits from mapped pixels
    → [Module 3] Reverse byte transposition
    → [Module 2] Reverse RC4 XOR (same operation — XOR is symmetric)
    → [Module 1] AES-256-CBC decrypt
    → plaintext message

Usage:
  python decode.py --stego stego.png \
                   --enc-pass myEncPassword --stego-pass myStegoPassword
"""

import argparse
import numpy as np
from PIL import Image

from modules.key_setup           import setup_keys
from modules.aes_layer           import aes_decrypt
from modules.rc4_layer           import rc4_xor
from modules.transposition_layer import transpose_decrypt
from modules.expansion_box       import (generate_expansion_box, extract_bits,
                                          bytes_to_bits, bits_to_bytes)


def decode(stego_path: str,
           enc_password: str,
           stego_password: str,
           verbose: bool = True) -> str:
    """
    Full decoding pipeline.

    Parameters
    ----------
    stego_path    : path to the stego image
    enc_password  : AES encryption password (must match encoder)
    stego_password: stego expansion box password (must match encoder)
    verbose       : print progress steps

    Returns
    -------
    message : the recovered plaintext string
    """

    # ── Load stego image + read nonce from metadata ───────────────────────────
    if verbose:
        print("[*] Loading stego image...")
    stego_img = Image.open(stego_path).convert('RGB')
    stego_array = np.array(stego_img)
    H, W = stego_array.shape[:2]
    if verbose:
        print(f"    Image size: {W}×{H}")

    # Read nonce from PNG metadata
    nonce_hex = stego_img.info.get('stego_nonce')
    if nonce_hex is None:
        raise ValueError(
            "No stego nonce found in image metadata. "
            "This image may not have been encoded with StegoCrypt, "
            "or the metadata was stripped (e.g. by social media compression)."
        )
    nonce = bytes.fromhex(nonce_hex)
    if verbose:
        print(f"    Nonce from metadata: {nonce.hex()}")

    # ── Phase 0: Regenerate identical keys ───────────────────────────────────
    if verbose:
        print("[*] Regenerating keys from passwords + nonce...")
    keys = setup_keys(enc_password, stego_password, W, H, nonce=nonce)

    # ── Phase 2 (reverse): Read length header first ───────────────────────────
    # We first extract just 4 bytes (32 bits) to learn the payload size,
    # then extract the full payload.
    if verbose:
        print("[*] Reading payload length header...")

    header_bits = 4 * 8   # 4 bytes = 32 bits
    temp_coords = generate_expansion_box(keys['stego_seed'], W, H, header_bits)
    header_bit_str = extract_bits(stego_array, temp_coords, header_bits)
    header_bytes = bits_to_bytes(header_bit_str)
    payload_len = int.from_bytes(header_bytes, byteorder='big')

    if verbose:
        print(f"    Payload length from header: {payload_len} bytes")

    # Sanity check
    max_reasonable = W * H * 3 // 8
    if payload_len <= 0 or payload_len > max_reasonable:
        raise ValueError(
            f"Invalid payload length {payload_len}. "
            "Wrong password, wrong image, or corrupted file."
        )

    # ── Phase 2: Extract full payload bits ────────────────────────────────────
    if verbose:
        print("[*] Extracting hidden bits using expansion box...")
    total_bits = (4 + payload_len) * 8   # header + payload

    pixel_coords = generate_expansion_box(keys['stego_seed'], W, H, total_bits)
    all_bit_str = extract_bits(stego_array, pixel_coords, total_bits)

    # Skip the header bits, take only the payload
    payload_bit_str = all_bit_str[header_bits:]
    diffused = bits_to_bytes(payload_bit_str)

    if verbose:
        print(f"    Extracted {payload_len} bytes of payload")

    # ── Phase 1c (reverse): Undo byte transposition ───────────────────────────
    if verbose:
        print("[*] Reversing byte transposition...")
    confused = transpose_decrypt(diffused, keys['stego_seed'])

    # ── Phase 1b (reverse): Undo RC4 XOR (identical operation) ───────────────
    if verbose:
        print("[*] Reversing RC4 XOR layer...")
    ciphertext = rc4_xor(confused, keys['stego_seed'])

    # ── Phase 1a (reverse): AES-256-CBC decrypt ───────────────────────────────
    if verbose:
        print("[*] AES-256-CBC decrypting...")
    try:
        plaintext_bytes = aes_decrypt(ciphertext, keys['aes_key'], keys['iv'])
    except Exception as e:
        raise ValueError(
            f"AES decryption failed: {e}\n"
            "This usually means the encryption password is wrong."
        )

    message = plaintext_bytes.decode('utf-8')

    if verbose:
        print(f"\n[+] Message successfully extracted!")
        print(f"    Length: {len(message)} characters")

    return message


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='StegoCrypt Decoder')
    parser.add_argument('--stego',      required=True,  help='Path to stego image')
    parser.add_argument('--enc-pass',   required=True,  help='AES encryption password')
    parser.add_argument('--stego-pass', required=True,  help='Stego expansion box password')
    parser.add_argument('--quiet',      action='store_true', help='Only print the message')
    args = parser.parse_args()

    try:
        message = decode(
            stego_path    = args.stego,
            enc_password  = args.enc_pass,
            stego_password= args.stego_pass,
            verbose       = not args.quiet
        )
        print(f"\nMessage: {message}")
    except ValueError as e:
        print(f"\n[!] Decoding failed: {e}")
        exit(1)
