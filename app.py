import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import streamlit as st
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from architecture import NanoTransformer
from data_utils import get_dataloader

# 1. Setup & Page Config
st.set_page_config(page_title="Nano-GPT Lab", layout="wide")
st.title("🧠 Nano-GPT: Trained Cricket Model")

# Define the same wrapper used in train.py to ensure weights load correctly
class TrainableModel(torch.nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        self.transformer = NanoTransformer(n_layers, d_model, n_heads)
        self.fc = torch.nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, weights = self.transformer(x)
        return self.fc(x), weights

# 2. Load Data and Model
raw_text = "Virat Kohli plays for India. Cricket is a team sport. Batsman hits the ball." * 100
_, tokenizer = get_dataloader(raw_text, seq_length=4, batch_size=16)

# Initialize with same hyperparameters as train.py
model = TrainableModel(tokenizer.vocab_size, d_model=128, n_layers=2, n_heads=4)

if os.path.exists("cricket_gpt.pth"):
    model.load_state_dict(torch.load("cricket_gpt.pth"))
    model.eval()
    st.sidebar.success("✅ Trained weights loaded!")
else:
    st.sidebar.warning("⚠️ No weights found. Run train.py first.")

# 3. UI Modes
mode = st.sidebar.radio("Choose Mode", ["Visualizer", "Cricket Prediction"])

if mode == "Visualizer":
    text_in = st.text_input("Analyze attention:", "Virat Kohli hits ball")
    tokens = text_in.split()
    if len(tokens) > 1:
        # Convert text to IDs
        ids = torch.tensor([tokenizer.encode(text_in)]).long()
        try:
            _, weights = model(ids)
            fig, ax = plt.subplots()
            sns.heatmap(weights[0][0, 0].detach().numpy(), 
                        xticklabels=tokens, yticklabels=tokens, annot=True, ax=ax)
            st.pyplot(fig)
        except Exception:
            st.error("Words not in vocabulary. Use: Virat, Kohli, India, Cricket, Batsman, hits, ball")

elif mode == "Cricket Prediction":
    st.subheader("🏏 Generate Next Word")
    seed_text = st.selectbox("Start a sentence:", ["Virat", "Cricket", "Batsman"])
    
    if st.button("Predict"):
        ids = torch.tensor([tokenizer.encode(seed_text)]).long()
        logits, _ = model(ids)
        next_token_id = torch.argmax(logits[0, -1, :]).item()
        prediction = tokenizer.decode([next_token_id])
        st.success(f"Input: **{seed_text}** → Prediction: **{prediction}**")