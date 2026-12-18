import random
import string

def generate_password(length=12):
    if length < 8:
        raise ValueError("Password length should be at least 8 characters for security.")

    # Character sets
    lower = string.ascii_lowercase
    upper = string.ascii_uppercase
    digits = string.digits
    symbols = string.punctuation
    all_chars = string.ascii_letters + digits + symbols

    # Guarantee at least one character from each category
    password_chars = [
        random.choice(lower),
        random.choice(upper),
        random.choice(digits),
        random.choice(symbols)
    ]

    # Fill the remaining length randomly
    for _ in range(length - 4):
        password_chars.append(random.choice(all_chars))

    # Shuffle so guaranteed characters aren't always in the first 4 positions
    random.shuffle(password_chars)
    return "".join(password_chars)

if __name__ == "__main__":
    print("=== Secure Random Password Generator ===")
    try:
        user_length = int(input("Enter desired password length (min 8): "))
        generated = generate_password(user_length)
        print(f"Generated Password: {generated}")
    except ValueError as e:
        print(f"Input Error: {e}")