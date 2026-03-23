"""
steg_check.py — Module 5: Statistical Self-Check
==================================================
Checks whether the stego image looks statistically suspicious.
Runs before the image is sent — warns you if an analyst could detect tampering.

Why this matters:
  A naïve LSB tool embeds bits uniformly across all pixels.
  This makes the LSB distribution unnaturally uniform (50% 0s, 50% 1s),
  which is easily caught by a chi-square test — a standard steganalysis tool.

  Our adaptive + expansion-box approach already reduces this problem,
  but we verify it quantitatively before sending.

Tests performed:
  1. LSB Chi-Square Test   : checks if LSB distribution looks suspiciously uniform
  2. Histogram Comparison  : visualises how much the pixel value distribution shifted
  3. PSNR                  : Peak Signal-to-Noise Ratio — how much visual quality was lost
                             (>40 dB = imperceptible to humans)

These are standard metrics in steganography literature and are
directly explainable during viva without going beyond Unit 3.
"""

import numpy as np
from PIL import Image
from scipy.stats import chisquare


# ── Test 1: LSB Chi-Square ─────────────────────────────────────────────────────

def lsb_chi_square_test(img_array: np.ndarray) -> dict:
    """
    Chi-square test on the LSB distribution of all channels.

    Theory:
      In a natural image, LSBs are roughly but not perfectly uniform.
      After naïve LSB steganography, LSBs become nearly exactly 50/50.
      Chi-square measures how far the observed distribution is from
      a perfectly uniform distribution.

      Low chi-square statistic  → suspicious (too uniform = likely hidden data)
      High chi-square statistic → natural (uneven, like a real image)

    We test each channel (R, G, B) separately.

    Returns
    -------
    dict with per-channel results and an overall verdict.
    """
    results = {}
    channels = ['R', 'G', 'B']
    SUSPICION_THRESHOLD = 0.05   # p-value; below this = suspicious

    for i, ch in enumerate(channels):
        channel_data = img_array[:, :, i].flatten()
        lsbs = channel_data & 1   # extract LSBs

        count_0 = int(np.sum(lsbs == 0))
        count_1 = int(np.sum(lsbs == 1))
        total   = count_0 + count_1
        expected = total / 2.0    # expected if perfectly uniform

        stat, p_value = chisquare([count_0, count_1], f_exp=[expected, expected])

        results[ch] = {
            'count_0':  count_0,
            'count_1':  count_1,
            'chi_stat': round(stat, 4),
            'p_value':  round(p_value, 6),
            'suspicious': p_value > SUSPICION_THRESHOLD  # high p = too uniform
        }

    overall_suspicious = any(r['suspicious'] for r in results.values())
    results['verdict'] = 'SUSPICIOUS' if overall_suspicious else 'OK'
    return results


# ── Test 2: Histogram Comparison ──────────────────────────────────────────────

def histogram_comparison(original: np.ndarray, stego: np.ndarray) -> dict:
    """
    Compare pixel value histograms of original vs stego image.

    A good steganography tool makes minimal changes to the histogram.
    Large histogram shifts indicate detectable embedding.

    Returns
    -------
    dict with per-channel mean absolute difference in histogram bins
    and an overall distortion score.
    """
    results = {}
    channels = ['R', 'G', 'B']

    for i, ch in enumerate(channels):
        orig_hist  = np.bincount(original[:, :, i].flatten(), minlength=256)
        stego_hist = np.bincount(stego[:, :, i].flatten(), minlength=256)
        diff = np.abs(orig_hist.astype(int) - stego_hist.astype(int))
        results[ch] = {
            'mean_diff':  round(float(np.mean(diff)), 4),
            'max_diff':   int(np.max(diff)),
            'total_diff': int(np.sum(diff))
        }

    # Overall distortion: average mean_diff across channels
    avg_distortion = np.mean([results[ch]['mean_diff'] for ch in channels])
    results['avg_distortion'] = round(float(avg_distortion), 4)
    results['verdict'] = 'OK' if avg_distortion < 5.0 else 'HIGH DISTORTION'
    return results


# ── Test 3: PSNR ──────────────────────────────────────────────────────────────

def compute_psnr(original: np.ndarray, stego: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio between original and stego image.

    PSNR measures the ratio of maximum possible signal power to
    the noise introduced by embedding. Higher = better quality.

    Interpretation:
      > 40 dB  : imperceptible — human eye cannot detect the change
      30–40 dB : minor, mostly imperceptible changes
      < 30 dB  : visible distortion — embedding is too aggressive

    Formula: PSNR = 10 × log10( MAX² / MSE )
      where MAX = 255 (max pixel value), MSE = mean squared error
    """
    original_f = original.astype(float)
    stego_f    = stego.astype(float)
    mse = np.mean((original_f - stego_f) ** 2)

    if mse == 0:
        return float('inf')   # identical images

    psnr = 10 * np.log10((255.0 ** 2) / mse)
    return round(float(psnr), 2)


# ── Master check function ──────────────────────────────────────────────────────

def run_all_checks(original: np.ndarray, stego: np.ndarray) -> dict:
    """
    Run all statistical checks and return a combined report.

    Parameters
    ----------
    original : numpy array of original cover image
    stego    : numpy array of stego image after embedding

    Returns
    -------
    report : dict with all test results and a final PASS/WARN verdict
    """
    chi_results  = lsb_chi_square_test(stego)
    hist_results = histogram_comparison(original, stego)
    psnr_value   = compute_psnr(original, stego)

    overall_pass = (
        chi_results['verdict'] == 'OK' and
        hist_results['verdict'] == 'OK' and
        psnr_value > 40.0
    )

    return {
        'chi_square':  chi_results,
        'histogram':   hist_results,
        'psnr_db':     psnr_value,
        'psnr_verdict': 'OK' if psnr_value > 40.0 else 'LOW QUALITY',
        'final':       'PASS — image looks natural' if overall_pass
                       else 'WARN — image may be detectable'
    }


def print_report(report: dict):
    """Pretty-print the check report to the terminal."""
    print("\n" + "="*52)
    print("  STEGANOGRAPHY QUALITY REPORT")
    print("="*52)

    print("\n[1] LSB Chi-Square Test")
    chi = report['chi_square']
    for ch in ['R', 'G', 'B']:
        flag = "SUSPICIOUS" if chi[ch]['suspicious'] else "ok"
        print(f"    {ch}: p={chi[ch]['p_value']:.4f}  chi={chi[ch]['chi_stat']:.2f}  [{flag}]")
    print(f"    Verdict: {chi['verdict']}")

    print("\n[2] Histogram Comparison")
    hist = report['histogram']
    for ch in ['R', 'G', 'B']:
        print(f"    {ch}: mean_diff={hist[ch]['mean_diff']}  max_diff={hist[ch]['max_diff']}")
    print(f"    Avg distortion: {hist['avg_distortion']}  [{hist['verdict']}]")

    print(f"\n[3] PSNR: {report['psnr_db']} dB  [{report['psnr_verdict']}]")
    print(f"    (>40 dB = imperceptible to human eye)")

    print(f"\n{'='*52}")
    print(f"  FINAL: {report['final']}")
    print(f"{'='*52}\n")


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # Simulate a clean image and a slightly modified stego image
    original = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    stego    = original.copy()

    # Simulate embedding: flip some LSBs in a scattered pattern
    rng = np.random.default_rng(42)
    rows = rng.integers(0, 300, 1000)
    cols = rng.integers(0, 300, 1000)
    chs  = rng.integers(0, 3, 1000)
    for r, c, ch in zip(rows, cols, chs):
        stego[r, c, ch] = (stego[r, c, ch] & 0xFE) | rng.integers(0, 2)

    report = run_all_checks(original, stego)
    print_report(report)
