# StegoCrypt — Multi-Layer Steganography System
**CSDC0334 Information Security Lab Project**

---

## Project Structure

```
stego_project/
│
├── modules/
│   ├── key_setup.py            Module 0 — Key derivation (SHA-256)
│   ├── aes_layer.py            Module 1 — AES-256-CBC encryption
│   ├── rc4_layer.py            Module 2 — RC4 XOR confusion layer
│   ├── transposition_layer.py  Module 3 — Byte transposition diffusion
│   ├── expansion_box.py        Module 4 — Expansion box pixel mapping
│   └── steg_check.py           Module 5 — Statistical self-check
│
├── encode.py                   Main encoder (uses all modules)
├── decode.py                   Main decoder (reverses all modules)
├── requirements.txt            Python dependencies
└── README.md                   This file
```

---

## Security Layers

```
Plaintext
  → AES-256-CBC (Lab 4/5)       — encrypts content
  → RC4 XOR (Lab 5)             — confusion: hides AES fingerprint
  → Byte transposition (Lab 2)  — diffusion: scatters byte positions
  → Expansion box               — scatter bits across image (novel)
  → Adaptive LSB embed          — minimal visual distortion
  → Statistical self-check      — verify undetectability
```

---

## Two-Password Design

| Password      | Protects                            |
|---------------|-------------------------------------|
| enc_password  | AES key — what the message says     |
| stego_password| Expansion box — where bits are hidden|

Breaking one password does NOT compromise the other.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Encode (hide a message)
```bash
python encode.py \
  --cover    photo.png \
  --message  "Meet me at midnight" \
  --enc-pass    "myEncryptionPassword" \
  --stego-pass  "myStegoPassword" \
  --output   stego.png
```

### Decode (extract message)
```bash
python decode.py \
  --stego      stego.png \
  --enc-pass   "myEncryptionPassword" \
  --stego-pass "myStegoPassword"
```

---

## Module-by-module testing

Each module has its own `if __name__ == '__main__'` test. Run any module directly:

```bash
python modules/key_setup.py
python modules/aes_layer.py
python modules/rc4_layer.py
python modules/transposition_layer.py
python modules/expansion_box.py
python modules/steg_check.py
```

---

## Syllabus Coverage

| Module              | Lab / Unit reference              |
|---------------------|-----------------------------------|
| key_setup.py        | SHA-256 — Unit 1/2                |
| aes_layer.py        | Lab 3, 4 (S-AES → AES) + Lab 5 (CBC mode) |
| rc4_layer.py        | Lab 5 (RC4, symmetric encryption) |
| transposition_layer | Lab 2 (transposition cipher)      |
| expansion_box.py    | Unit 1 (confusion/diffusion)      |
| steg_check.py       | Unit 1 (steganography)            |

---

## Important Notes

- Use **PNG** format only. JPEG compression destroys LSB data.
- The **nonce** is stored in PNG metadata — it is not secret.
- The **two passwords must be different** for security guarantees.
- Minimum image size for an N-character message: `W × H > N × 11` pixels (approximate).
