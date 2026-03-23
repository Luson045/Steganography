pip install -r requirements.txt

# Hide a message
python encode.py --cover photo.png --message "secret" --enc-pass "pass1" --stego-pass "pass2" --output stego.png

# Recover it
python decode.py --stego stego.png --enc-pass "pass1" --stego-pass "pass2"