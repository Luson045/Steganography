"""
encode.py — Main Encoder
=========================
Orchestrates all modules to hide a secret message inside a cover image.

Pipeline:
  message
    → [Module 1] AES-256-CBC encrypt
    → [Module 2] RC4 XOR confusion
    → [Module 3] Byte transposition diffusion
    → [Module 0] Expansion box generation (stego seed)
    → [Module 4] Adaptive LSB embed into cover image
    → [Module 5] Statistical self-check
    → stego image saved with nonce in metadata

Usage:
  python encode.py --cover image.png --message "secret text" \
                   --enc-pass myEncPassword --stego-pass myStegoPassword \
                   --output stego.png
"""

import argparse
import json
import numpy as np
from PIL import Image, PngImagePlugin

# Import all modules
from modules.key_setup         import setup_keys
from modules.aes_layer         import aes_encrypt
from modules.rc4_layer         import rc4_xor
from modules.transposition_layer import transpose_encrypt
from modules.expansion_box     import (generate_expansion_box, embed_bits,
                                        bytes_to_bits)
from modules.steg_check        import run_all_checks, print_report


def encode(cover_path: str,
           message: str,
           enc_password: str,
           stego_password: str,
           output_path: str,
           verbose: bool = True):
    """
    Full encoding pipeline.

    Parameters
    ----------
    cover_path    : path to the cover (carrier) image (PNG recommended)
    message       : secret text message to hide
    enc_password  : password for AES encryption
    stego_password: password for expansion box (must be different!)
    output_path   : where to save the stego image
    verbose       : print progress steps
    """

    # ── Load image ────────────────────────────────────────────────────────────
    if verbose:
        print("[*] Loading cover image...")
    cover_img = Image.open(cover_path).convert('RGB')
    cover_array = np.array(cover_img)
    H, W = cover_array.shape[:2]
    if verbose:
        print(f"    Image size: {W}×{H} pixels  ({W*H} total pixels)")

    # ── Phase 0: Key setup ────────────────────────────────────────────────────
    if verbose:
        print("[*] Deriving keys...")
    keys = setup_keys(enc_password, stego_password, W, H)
    nonce = keys['nonce']
    if verbose:
        print(f"    Nonce: {nonce.hex()}")
        print(f"    AES key (first 8 bytes): {keys['aes_key'][:8].hex()}...")
        print(f"    Stego seed (first 8 bytes): {keys['stego_seed'][:8].hex()}...")

    # ── Phase 1a: AES-256-CBC encryption ─────────────────────────────────────
    if verbose:
        print("[*] Step 1 — AES-256-CBC encrypting message...")
    plaintext_bytes = message.encode('utf-8')
    ciphertext = aes_encrypt(plaintext_bytes, keys['aes_key'], keys['iv'])
    if verbose:
        print(f"    Plaintext : {len(plaintext_bytes)} bytes")
        print(f"    Ciphertext: {len(ciphertext)} bytes")

    # ── Phase 1b: RC4 XOR confusion layer ────────────────────────────────────
    if verbose:
        print("[*] Step 2 — RC4 XOR confusion layer...")
    confused = rc4_xor(ciphertext, keys['stego_seed'])
    if verbose:
        print(f"    RC4 XOR applied. Output: {len(confused)} bytes")

    # ── Phase 1c: Byte transposition diffusion ────────────────────────────────
    if verbose:
        print("[*] Step 3 — Byte transposition (diffusion)...")
    diffused = transpose_encrypt(confused, keys['stego_seed'])
    if verbose:
        print(f"    Transposition applied. Output: {len(diffused)} bytes")

    # We also embed a 4-byte length header so decoder knows how many bits to read
    # Format: [4 bytes: payload length] + [payload bytes]
    payload_len = len(diffused)
    full_payload = payload_len.to_bytes(4, byteorder='big') + diffused
    if verbose:
        print(f"    Total payload (with length header): {len(full_payload)} bytes")

    # ── Phase 2: Expansion box + adaptive LSB embedding ──────────────────────
    if verbose:
        print("[*] Step 4 — Generating expansion box...")
    bit_string = bytes_to_bits(full_payload)
    num_bits = len(bit_string)

    pixel_coords = generate_expansion_box(keys['stego_seed'], W, H, num_bits)
    if verbose:
        print(f"    Mapping {num_bits} bits to {len(pixel_coords)} pixels "
              f"spread across {W}×{H} image")

    if verbose:
        print("[*] Step 5 — Embedding bits (adaptive LSB)...")
    stego_array = embed_bits(cover_array, pixel_coords, bit_string)

    # ── Phase 3: Statistical self-check ──────────────────────────────────────
    if verbose:
        print("[*] Step 6 — Running statistical self-check...")
    report = run_all_checks(cover_array, stego_array)
    if verbose:
        print_report(report)

    if 'WARN' in report['final']:
        print("[!] WARNING: Stego image may be statistically detectable.")
        print("    Consider using a larger cover image or a shorter message.")

    # ── Save stego image with nonce in PNG metadata ───────────────────────────
    if verbose:
        print(f"[*] Saving stego image to: {output_path}")

    stego_img = Image.fromarray(stego_array)

    # Store nonce in PNG text metadata (not secret, just needs to travel with image)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("stego_nonce", nonce.hex())

    stego_img.save(output_path, format='PNG', pnginfo=meta)

    if verbose:
        print(f"[+] Done! Stego image saved.")
        print(f"    Nonce stored in PNG metadata: {nonce.hex()}")
        print(f"    Share this image. Keep both passwords secret.")

    return report


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='StegoCrypt Encoder')
    parser.add_argument('--cover',      required=True,  help='Path to cover image (PNG)')
    parser.add_argument('--message',    required=True,  help='Secret message to hide')
    parser.add_argument('--enc-pass',   required=True,  help='AES encryption password')
    parser.add_argument('--stego-pass', required=True,  help='Stego expansion box password')
    parser.add_argument('--output',     required=True,  help='Output stego image path')
    parser.add_argument('--quiet',      action='store_true', help='Suppress progress output')
    args = parser.parse_args()

    encode(
        cover_path    = args.cover,
        message       = args.message,
        enc_password  = args.enc_pass,
        stego_password= args.stego_pass,
        output_path   = args.output,
        verbose       = not args.quiet
    )
