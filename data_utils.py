import torch
from torch.utils.data import Dataset, DataLoader

class CricketTokenizer:
    def __init__(self, text):
        # Create a unique list of words from the training text
        self.words = sorted(list(set(text.split())))
        self.vocab_size = len(self.words)
        self.word_to_id = {word: i for i, word in enumerate(self.words)}
        self.id_to_word = {i: word for i, word in enumerate(self.words)}

    def encode(self, text):
        return [self.word_to_id.get(w, 0) for w in text.split()]

    def decode(self, ids):
        return " ".join([self.id_to_word.get(i, "<UNK>") for i in ids])

class TextDataset(Dataset):
    def __init__(self, tokens, seq_length):
        self.tokens = torch.tensor(tokens)
        self.seq_length = seq_length

    def __len__(self):
        # Ensure we don't go out of bounds
        return len(self.tokens) - self.seq_length

    def __getitem__(self, idx):
        # x is the input sequence, y is the sequence shifted by one (target)
        x = self.tokens[idx : idx + self.seq_length]
        y = self.tokens[idx + 1 : idx + self.seq_length + 1]
        return x, y

# The function name train.py is looking for
def get_dataloader(text, seq_length, batch_size):
    tokenizer = CricketTokenizer(text)
    tokens = tokenizer.encode(text)
    dataset = TextDataset(tokens, seq_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True), tokenizer