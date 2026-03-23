"""
app.py — StegoCrypt Web GUI
============================
Flask backend serving the GUI and handling encode/decode requests.
Uses Server-Sent Events (SSE) to stream step-by-step visualization
to the browser in real time.

Run:
    python app.py
Then open: http://localhost:5000
"""

import os
import io
import json
import base64
import time
import threading
import queue
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, send_file
from PIL import Image, PngImagePlugin

# Add project root to path so modules are found
import sys
sys.path.insert(0, os.path.dirname(__file__))

from modules.key_setup           import setup_keys
from modules.aes_layer           import aes_encrypt, aes_decrypt
from modules.rc4_layer           import rc4_xor
from modules.transposition_layer import transpose_encrypt, transpose_decrypt
from modules.expansion_box       import (generate_expansion_box, embed_bits,
                                          extract_bits, bytes_to_bits, bits_to_bytes)
from modules.steg_check          import run_all_checks

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# ── Helpers ────────────────────────────────────────────────────────────────────

def img_array_to_b64(arr: np.ndarray) -> str:
    """Convert numpy image array to base64 PNG string for browser display."""
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def arr_to_png_bytes(arr: np.ndarray, nonce_hex: str = None) -> bytes:
    """Convert array to PNG bytes, optionally embedding nonce metadata."""
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    if nonce_hex:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("stego_nonce", nonce_hex)
        img.save(buf, format='PNG', pnginfo=meta)
    else:
        img.save(buf, format='PNG')
    return buf.getvalue()


def bytes_preview(b: bytes, n: int = 24) -> str:
    """Return hex preview of first n bytes."""
    preview = b[:n].hex()
    return preview + ('...' if len(b) > n else '')


def bit_preview(bits: str, n: int = 64) -> str:
    """Return preview of first n bits."""
    return bits[:n] + ('...' if len(bits) > n else '')


# ── SSE Encode ─────────────────────────────────────────────────────────────────

def encode_stream(image_bytes, message, enc_pass, stego_pass, visualize):
    """
    Generator that yields SSE events for each encoding step.
    Each event is a JSON object with: step, title, description, data, image_b64
    """
    def event(step, total, title, desc, extra=None, img_b64=None):
        payload = {
            'step': step, 'total': total,
            'title': title, 'description': desc,
            'extra': extra or {},
            'image_b64': img_b64,
            'done': False
        }
        return f"data: {json.dumps(payload)}\n\n"

    def done_event(img_b64, nonce_hex, report):
        payload = {
            'done': True,
            'image_b64': img_b64,
            'nonce': nonce_hex,
            'report': report
        }
        return f"data: {json.dumps(payload)}\n\n"

    def error_event(msg):
        return f"data: {json.dumps({'error': msg})}\n\n"

    TOTAL = 7
    delay = 0.8 if visualize else 0

    try:
        # ── Load image ────────────────────────────────────────────────────────
        cover_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        cover_arr = np.array(cover_img)
        H, W = cover_arr.shape[:2]
        cover_b64 = img_array_to_b64(cover_arr)

        yield event(1, TOTAL, "Image loaded",
                    f"Cover image: {W}×{H} pixels ({W*H:,} total). "
                    f"Max capacity: ~{W*H*3//8//1024} KB.",
                    {'width': W, 'height': H, 'pixels': W*H},
                    cover_b64)
        time.sleep(delay)

        # ── Key setup ─────────────────────────────────────────────────────────
        keys = setup_keys(enc_pass, stego_pass, W, H)
        nonce = keys['nonce']

        yield event(2, TOTAL, "Keys derived (SHA-256)",
                    "Two independent secrets derived from your passwords. "
                    "AES key owns encryption. Stego seed owns pixel mapping. "
                    "Neither compromises the other.",
                    {
                        'aes_key_preview':   keys['aes_key'][:8].hex() + '...',
                        'stego_seed_preview': keys['stego_seed'][:8].hex() + '...',
                        'iv_preview':        keys['iv'][:8].hex() + '...',
                        'nonce':             nonce.hex(),
                    })
        time.sleep(delay)

        # ── AES encrypt ───────────────────────────────────────────────────────
        plaintext_bytes = message.encode('utf-8')
        ciphertext = aes_encrypt(plaintext_bytes, keys['aes_key'], keys['iv'])

        yield event(3, TOTAL, "Step 1 — AES-256-CBC encryption",
                    f"Plaintext ({len(plaintext_bytes)} bytes) encrypted to "
                    f"ciphertext ({len(ciphertext)} bytes) using CBC mode. "
                    f"Each block depends on the previous — no repeating patterns.",
                    {
                        'plaintext_len':  len(plaintext_bytes),
                        'ciphertext_len': len(ciphertext),
                        'ciphertext_preview': bytes_preview(ciphertext),
                        'lab': 'Lab 4 + Lab 5'
                    })
        time.sleep(delay)

        # ── RC4 XOR ───────────────────────────────────────────────────────────
        confused = rc4_xor(ciphertext, keys['stego_seed'])

        yield event(4, TOTAL, "Step 2 — RC4 XOR confusion",
                    "RC4 keystream XOR'd with AES ciphertext. "
                    "Hides the AES algorithm fingerprint. "
                    "Output has no statistical signature of either cipher.",
                    {
                        'before_preview': bytes_preview(ciphertext),
                        'after_preview':  bytes_preview(confused),
                        'lab': 'Lab 5 (RC4)'
                    })
        time.sleep(delay)

        # ── Transposition ─────────────────────────────────────────────────────
        diffused = transpose_encrypt(confused, keys['stego_seed'])
        full_payload = len(diffused).to_bytes(4, 'big') + diffused
        bit_string = bytes_to_bits(full_payload)

        yield event(5, TOTAL, "Step 3 — Byte transposition (diffusion)",
                    f"Byte positions shuffled using stego seed. "
                    f"Any local pattern is now spread non-locally. "
                    f"Total payload: {len(full_payload)} bytes = {len(bit_string)} bits.",
                    {
                        'before_preview': bytes_preview(confused),
                        'after_preview':  bytes_preview(diffused),
                        'total_bits':     len(bit_string),
                        'lab': 'Lab 2 + Unit 1'
                    })
        time.sleep(delay)

        # ── Expansion box + embed ─────────────────────────────────────────────
        pixel_coords = generate_expansion_box(keys['stego_seed'], W, H, len(bit_string))

        # Build a visualization image: highlight used pixels in red on a dark overlay
        vis_arr = cover_arr.copy()
        if visualize:
            overlay = cover_arr.copy().astype(np.float32)
            overlay *= 0.4   # darken
            for (r, c) in pixel_coords[:500]:   # show first 500 for perf
                overlay[max(0,r-1):r+2, max(0,c-1):c+2] = [220, 60, 60]
            vis_b64 = img_array_to_b64(overlay.astype(np.uint8))
        else:
            vis_b64 = None

        yield event(6, TOTAL, "Step 4 — Expansion box mapping",
                    f"Fisher-Yates shuffle mapped {len(bit_string)} bits to "
                    f"{len(pixel_coords)} unique pixels scattered across the image. "
                    f"Red dots show mapped pixel locations (first 500 shown).",
                    {
                        'bits':          len(bit_string),
                        'pixels_used':   len(pixel_coords),
                        'total_pixels':  W * H,
                        'coverage_pct':  round(len(pixel_coords) / (W*H) * 100, 3),
                    },
                    vis_b64)
        time.sleep(delay)

        # ── Embed + check ─────────────────────────────────────────────────────
        stego_arr = embed_bits(cover_arr, pixel_coords, bit_string)
        report = run_all_checks(cover_arr, stego_arr)
        stego_b64 = img_array_to_b64(stego_arr)

        # Build side-by-side diff visualization
        if visualize:
            diff = np.abs(cover_arr.astype(int) - stego_arr.astype(int))
            diff_amplified = np.clip(diff * 40, 0, 255).astype(np.uint8)
            diff_b64 = img_array_to_b64(diff_amplified)
        else:
            diff_b64 = None

        yield event(7, TOTAL, "Step 5 — Adaptive LSB embedding",
                    f"Bits embedded into image using adaptive LSB. "
                    f"PSNR: {report['psnr_db']} dB (>40 = imperceptible). "
                    f"Difference image amplified 40× to reveal tiny changes.",
                    {
                        'psnr':           report['psnr_db'],
                        'chi_verdict':    report['chi_square']['verdict'],
                        'hist_verdict':   report['histogram']['verdict'],
                        'final':          report['final'],
                        'avg_distortion': report['histogram']['avg_distortion'],
                    },
                    diff_b64)
        time.sleep(delay * 0.5)

        # ── Done ──────────────────────────────────────────────────────────────
        png_bytes = arr_to_png_bytes(stego_arr, nonce.hex())
        final_b64 = 'data:image/png;base64,' + base64.b64encode(png_bytes).decode()

        report_clean = {
            'psnr':      report['psnr_db'],
            'final':     report['final'],
            'chi':       {ch: {
                              'p_value':   report['chi_square'][ch]['p_value'],
                              'chi_stat':  report['chi_square'][ch]['chi_stat'],
                              'suspicious': bool(report['chi_square'][ch]['suspicious']),
                          } for ch in ['R','G','B']},
            'hist_avg':  report['histogram']['avg_distortion'],
        }
        yield done_event(final_b64, nonce.hex(), report_clean)

    except Exception as e:
        yield error_event(str(e))


# ── SSE Decode ─────────────────────────────────────────────────────────────────

def decode_stream(image_bytes, enc_pass, stego_pass, visualize):
    """Generator that yields SSE events for each decoding step."""

    def event(step, total, title, desc, extra=None, img_b64=None):
        payload = {
            'step': step, 'total': total,
            'title': title, 'description': desc,
            'extra': extra or {},
            'image_b64': img_b64,
            'done': False
        }
        return f"data: {json.dumps(payload)}\n\n"

    def done_event(message):
        return f"data: {json.dumps({'done': True, 'message': message})}\n\n"

    def error_event(msg):
        return f"data: {json.dumps({'error': msg})}\n\n"

    TOTAL = 6
    delay = 0.8 if visualize else 0

    try:
        # ── Load stego image ──────────────────────────────────────────────────
        stego_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        stego_arr = np.array(stego_img)
        H, W = stego_arr.shape[:2]
        stego_b64 = img_array_to_b64(stego_arr)

        nonce_hex = stego_img.info.get('stego_nonce')
        if not nonce_hex:
            yield error_event("No stego nonce found in image metadata. "
                              "This image was not encoded with StegoCrypt, "
                              "or metadata was stripped (e.g. by WhatsApp/social media).")
            return
        nonce = bytes.fromhex(nonce_hex)

        yield event(1, TOTAL, "Stego image loaded",
                    f"Image: {W}×{H}. Nonce found in metadata: {nonce_hex}. "
                    f"Nonce is not secret — it just ensures key uniqueness per session.",
                    {'width': W, 'height': H, 'nonce': nonce_hex},
                    stego_b64)
        time.sleep(delay)

        # ── Key regen ─────────────────────────────────────────────────────────
        keys = setup_keys(enc_pass, stego_pass, W, H, nonce=nonce)

        yield event(2, TOTAL, "Keys regenerated (SHA-256)",
                    "Same passwords + same nonce + same image dimensions → "
                    "identical keys reproduced. No keys were ever stored or transmitted.",
                    {
                        'aes_key_preview':   keys['aes_key'][:8].hex() + '...',
                        'stego_seed_preview': keys['stego_seed'][:8].hex() + '...',
                    })
        time.sleep(delay)

        # ── Extract bits ──────────────────────────────────────────────────────
        header_bits = 32
        temp_coords = generate_expansion_box(keys['stego_seed'], W, H, header_bits)
        header_str = extract_bits(stego_arr, temp_coords, header_bits)
        payload_len = int.from_bytes(bits_to_bytes(header_str), 'big')

        if payload_len <= 0 or payload_len > W * H * 3 // 8:
            yield error_event(f"Invalid payload length ({payload_len}). "
                              "Wrong password or wrong image.")
            return

        total_bits = (4 + payload_len) * 8
        pixel_coords = generate_expansion_box(keys['stego_seed'], W, H, total_bits)

        if visualize:
            overlay = stego_arr.copy().astype(np.float32) * 0.4
            for (r, c) in pixel_coords[:500]:
                overlay[max(0,r-1):r+2, max(0,c-1):c+2] = [60, 200, 100]
            vis_b64 = img_array_to_b64(overlay.astype(np.uint8))
        else:
            vis_b64 = None

        all_bits = extract_bits(stego_arr, pixel_coords, total_bits)
        payload_bits = all_bits[header_bits:]
        diffused = bits_to_bytes(payload_bits)

        yield event(3, TOTAL, "Expansion box extraction",
                    f"Regenerated same pixel mapping → extracted {payload_len} bytes "
                    f"from {len(pixel_coords)} scattered pixels (green dots).",
                    {'payload_len': payload_len, 'pixels_read': len(pixel_coords)},
                    vis_b64)
        time.sleep(delay)

        # ── Reverse transposition ─────────────────────────────────────────────
        confused = transpose_decrypt(diffused, keys['stego_seed'])

        yield event(4, TOTAL, "Reversing byte transposition",
                    "Inverse permutation applied — bytes restored to their "
                    "pre-transposition order.",
                    {
                        'before_preview': bytes_preview(diffused),
                        'after_preview':  bytes_preview(confused),
                    })
        time.sleep(delay)

        # ── Reverse RC4 ───────────────────────────────────────────────────────
        ciphertext = rc4_xor(confused, keys['stego_seed'])

        yield event(5, TOTAL, "Reversing RC4 XOR",
                    "XOR with same RC4 keystream reverses the confusion layer. "
                    "XOR is its own inverse — encrypt and decrypt are identical.",
                    {
                        'before_preview': bytes_preview(confused),
                        'after_preview':  bytes_preview(ciphertext),
                    })
        time.sleep(delay)

        # ── AES decrypt ───────────────────────────────────────────────────────
        try:
            plaintext_bytes = aes_decrypt(ciphertext, keys['aes_key'], keys['iv'])
        except Exception:
            yield error_event("AES decryption failed. Wrong encryption password.")
            return

        message = plaintext_bytes.decode('utf-8')

        yield event(6, TOTAL, "AES-256-CBC decryption",
                    f"Ciphertext decrypted. Message recovered: {len(message)} characters.",
                    {'message_len': len(message)})
        time.sleep(delay * 0.5)

        yield done_event(message)

    except Exception as e:
        yield error_event(str(e))


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/encode', methods=['POST'])
def encode_route():
    image_file  = request.files.get('image')
    message     = request.form.get('message', '')
    enc_pass    = request.form.get('enc_pass', '')
    stego_pass  = request.form.get('stego_pass', '')
    visualize   = request.form.get('visualize', 'true') == 'true'

    if not image_file or not message or not enc_pass or not stego_pass:
        return jsonify({'error': 'All fields required'}), 400

    image_bytes = image_file.read()

    def generate():
        for chunk in encode_stream(image_bytes, message, enc_pass, stego_pass, visualize):
            yield chunk

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/decode', methods=['POST'])
def decode_route():
    image_file  = request.files.get('image')
    enc_pass    = request.form.get('enc_pass', '')
    stego_pass  = request.form.get('stego_pass', '')
    visualize   = request.form.get('visualize', 'true') == 'true'

    if not image_file or not enc_pass or not stego_pass:
        return jsonify({'error': 'All fields required'}), 400

    image_bytes = image_file.read()

    def generate():
        for chunk in decode_stream(image_bytes, enc_pass, stego_pass, visualize):
            yield chunk

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
