import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.optim as optim
from architecture import NanoTransformer  
from data_utils import get_dataloader      


raw_text = "Virat Kohli plays for India. Cricket is a team sport. Batsman hits the ball." * 100
dataloader, tokenizer = get_dataloader(raw_text, seq_length=4, batch_size=16)


class TrainableModel(torch.nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        self.transformer = NanoTransformer(n_layers, d_model, n_heads)
        self.fc = torch.nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.transformer(x)
        return self.fc(x)


model = TrainableModel(tokenizer.vocab_size, d_model=128, n_layers=2, n_heads=4)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

print("Training is starting...")
for epoch in range(10):
    total_loss = 0
    for x, y in dataloader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, tokenizer.vocab_size), y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} | Loss: {total_loss/len(dataloader):.4f}")

torch.save(model.state_dict(), "cricket_gpt.pth")
print("Successfully trained! Saved as cricket_gpt.pth")