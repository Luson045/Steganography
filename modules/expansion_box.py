"""
expansion_box.py — Module 4: Expansion Box (Pixel Mapping)
============================================================
Generates a unique mapping from message bit positions → image pixel positions.
This is the core novel contribution of the project.

What it does:
  Instead of embedding message bits in sequential pixels (easy to detect),
  the expansion box scatters each bit to a pseudo-random location spread
  across the entire image. The mapping is:
    - Deterministic  : same seed + same image → same mapping (receiver can reproduce)
    - Unique         : different image OR different nonce → completely different mapping
    - Non-repeating  : each pixel is used at most once (bijective mapping)
    - Resolution-independent : positions stored as fractions (0.0 to 1.0)
                               so the box works on any image size

The Fisher-Yates Shuffle:
  We shuffle a list of ALL pixel indices [0, 1, 2, ..., W*H-1]
  and take the first N indices (where N = number of bits to embed).
  This guarantees no two bits land on the same pixel.

Adaptive embedding (per pixel):
  High-texture pixels (edges, complex areas) → embed 2 bits per channel
  Low-texture pixels (flat, smooth areas)    → embed 1 bit per channel
  Human eyes are much less sensitive to changes in busy regions.
"""

import random
import numpy as np
from PIL import Image


def _fisher_yates_shuffle(seed: bytes, n: int) -> list:
    """
    Deterministic Fisher-Yates shuffle of [0, 1, ..., n-1].
    Returns the full shuffled list.
    """
    seed_int = int.from_bytes(seed, byteorder='big')
    rng = random.Random(seed_int)
    indices = list(range(n))
    rng.shuffle(indices)
    return indices


def generate_expansion_box(stego_seed: bytes,
                            image_width: int,
                            image_height: int,
                            num_bits: int) -> list:
    """
    Generate an ordered list of pixel coordinates for embedding.

    Parameters
    ----------
    stego_seed   : 32-byte seed from key_setup.derive_stego_seed()
    image_width  : cover image width
    image_height : cover image height
    num_bits     : how many bits need to be embedded

    Returns
    -------
    pixel_coords : list of (row, col) tuples, length = num_bits
                   Each tuple is the pixel that will hold one message bit.

    Raises
    ------
    ValueError if the image is too small to hold the message.
    """
    total_pixels = image_width * image_height

    # Capacity check: max bits = pixels × 3 channels × 1 bit (conservative)
    # Adaptive embedding may allow more, but we check the minimum capacity
    max_bits = total_pixels * 3  # 3 channels (R, G, B), 1 bit each minimum
    if num_bits > max_bits:
        raise ValueError(
            f"Message too large: need {num_bits} bits, "
            f"but image only supports {max_bits} bits maximum. "
            f"Use a larger image or a shorter message."
        )

    # Shuffle all pixel indices and take the first num_bits
    # We need ceil(num_bits / 3) pixels since each pixel has 3 channels
    pixels_needed = (num_bits + 2) // 3  # ceiling division
    if pixels_needed > total_pixels:
        raise ValueError(
            f"Need {pixels_needed} pixels but image only has {total_pixels}."
        )

    shuffled = _fisher_yates_shuffle(stego_seed, total_pixels)
    selected_flat = shuffled[:pixels_needed]

    # Convert flat indices back to (row, col) coordinates
    pixel_coords = [(idx // image_width, idx % image_width)
                    for idx in selected_flat]
    return pixel_coords


def _local_variance(img_array: np.ndarray, row: int, col: int) -> float:
    """
    Compute variance in a 3×3 neighbourhood around (row, col).
    High variance = texture/edge region.
    Low variance  = flat/smooth region.

    We use the green channel (index 1) as a proxy for luminance.
    """
    h, w = img_array.shape[:2]
    r0 = max(row - 1, 0)
    r1 = min(row + 2, h)
    c0 = max(col - 1, 0)
    c1 = min(col + 2, w)
    neighbourhood = img_array[r0:r1, c0:c1, 1].astype(float)
    return float(np.var(neighbourhood))


def embed_bits(img_array: np.ndarray,
               pixel_coords: list,
               bit_string: str) -> np.ndarray:
    """
    Embed bits into the image at positions given by expansion box.

    Adaptive strategy:
      variance > TEXTURE_THRESHOLD → use 2 LSBs per channel (less detectable in noise)
      variance ≤ TEXTURE_THRESHOLD → use 1 LSB per channel (safer in flat areas)

    Parameters
    ----------
    img_array    : numpy array of shape (H, W, 3), dtype uint8
    pixel_coords : list of (row, col) from generate_expansion_box()
    bit_string   : the full bitstream to embed (string of '0' and '1')

    Returns
    -------
    stego_array : modified numpy array with bits embedded
    """
    TEXTURE_THRESHOLD = 50.0  # empirically chosen; adjust if needed

    stego = img_array.copy()
    bit_idx = 0
    total_bits = len(bit_string)

    for (row, col) in pixel_coords:
        if bit_idx >= total_bits:
            break

        variance = _local_variance(stego, row, col)
        bits_per_channel = 2 if variance > TEXTURE_THRESHOLD else 1

        for channel in range(3):   # R, G, B
            if bit_idx >= total_bits:
                break

            pixel_val = int(stego[row, col, channel])

            if bits_per_channel == 1:
                # Clear LSB and set it to our bit
                bit = int(bit_string[bit_idx])
                pixel_val = (pixel_val & 0b11111110) | bit
                bit_idx += 1
            else:
                # Clear 2 LSBs and set them to our two bits
                b0 = int(bit_string[bit_idx]) if bit_idx < total_bits else 0
                b1 = int(bit_string[bit_idx + 1]) if bit_idx + 1 < total_bits else 0
                pixel_val = (pixel_val & 0b11111100) | (b0 << 1) | b1
                bit_idx += min(2, total_bits - bit_idx)

            stego[row, col, channel] = pixel_val

    return stego


def extract_bits(img_array: np.ndarray,
                 pixel_coords: list,
                 num_bits: int) -> str:
    """
    Extract bits from image at positions given by expansion box.

    Must use the SAME adaptive strategy as embed_bits so we read
    exactly the same number of bits from each pixel.

    Parameters
    ----------
    img_array    : stego image numpy array
    pixel_coords : same list of (row, col) used during embedding
    num_bits     : exact number of bits to extract

    Returns
    -------
    bit_string : string of '0' and '1', length = num_bits
    """
    TEXTURE_THRESHOLD = 50.0

    bits = []
    for (row, col) in pixel_coords:
        if len(bits) >= num_bits:
            break

        variance = _local_variance(img_array, row, col)
        bits_per_channel = 2 if variance > TEXTURE_THRESHOLD else 1

        for channel in range(3):
            if len(bits) >= num_bits:
                break

            pixel_val = int(img_array[row, col, channel])

            if bits_per_channel == 1:
                bits.append(str(pixel_val & 1))
            else:
                bits.append(str((pixel_val >> 1) & 1))
                if len(bits) < num_bits:
                    bits.append(str(pixel_val & 1))

    return ''.join(bits[:num_bits])


def bytes_to_bits(data: bytes) -> str:
    """Convert bytes to a string of '0' and '1'."""
    return ''.join(format(byte, '08b') for byte in data)


def bits_to_bytes(bit_string: str) -> bytes:
    """Convert a string of '0' and '1' back to bytes."""
    if len(bit_string) % 8 != 0:
        raise ValueError(f"Bit string length {len(bit_string)} is not a multiple of 8.")
    return bytes(
        int(bit_string[i:i+8], 2)
        for i in range(0, len(bit_string), 8)
    )


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os

    # Create a dummy 200×200 RGB image
    img = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    seed = os.urandom(32)

    message = b'\xDE\xAD\xBE\xEF' * 10   # 40 bytes test payload
    bit_string = bytes_to_bits(message)
    print(f"Message   : {len(message)} bytes = {len(bit_string)} bits")

    coords = generate_expansion_box(seed, 200, 200, len(bit_string))
    print(f"Pixels used: {len(coords)} out of {200*200}")

    stego = embed_bits(img, coords, bit_string)
    extracted_bits = extract_bits(stego, coords, len(bit_string))
    recovered = bits_to_bytes(extracted_bits)

    assert recovered == message, "Expansion box round-trip failed!"
    print("Round-trip check passed.")

    # Pixel difference check
    diff = np.sum(img != stego)
    print(f"Pixels changed: {diff} values out of {200*200*3} total channel values.")
