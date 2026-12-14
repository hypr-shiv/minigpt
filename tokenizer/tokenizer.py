

from pathlib import Path

from config import DATA_PATH


# STEP 1: Load the dataset

data_path = Path(DATA_PATH)
if not data_path.is_absolute():
    data_path = Path(__file__).resolve().parent.parent / data_path

with open(data_path, "r", encoding="utf-8") as file:
    text = file.read()

print("Dataset loaded successfully!")


# STEP 2: Create vocabulary

# Extract all unique characters
chars = sorted(list(set(text)))
vocab = chars

# Total number of unique characters
vocab_size = len(vocab)

print("\nVocabulary:", chars)
print("Vocabulary Size:", vocab_size)


# STEP 3: Create character-to-integer mapping

# Encoder mapping
stoi = {ch: i for i, ch in enumerate(chars)}

# Decoder mapping
itos = {i: ch for i, ch in enumerate(chars)}


# STEP 4: Create Encoder function

def encode(input_text):

    # Convert each character into its integer ID
    encoded = [stoi[ch] for ch in input_text]

    return encoded


# STEP 5: Create Decoder function

def decode(token_ids):

    # Convert each integer ID back into a character
    decoded = ''.join([itos[i] for i in token_ids])

    return decoded


# STEP 6: Test the tokenizer

sample_text = "First Citizen:"

encoded_text = encode(sample_text)

decoded_text = decode(encoded_text)

print("\nOriginal Text:", sample_text)

print("Encoded Text:", encoded_text)

print("Decoded Text:", decoded_text)


# STEP 7: Verify the tokenizer

assert decoded_text == sample_text

print("\nTokenizer working correctly!")


# STEP 8: Encode the complete dataset

encoded_dataset = encode(text)

print("\nTotal characters:", len(text))
print("Total tokens:", len(encoded_dataset))

print("\nFirst 30 token IDs:", encoded_dataset[:30])
