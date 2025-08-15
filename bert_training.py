import json
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torchtext.vocab import GloVe

# --- 1. Data Preprocessing (Same as before) ---
data = []
with open("News_Category_Dataset_v3.json", "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))
df = pd.DataFrame(data)
df['text'] = df['headline'] + " " + df['short_description']
df = df[['text', 'category']]

# Convert categories to numerical labels
le = LabelEncoder()
df['labels'] = le.fit_transform(df['category'])
num_labels = len(le.classes_)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['labels'], test_size=0.2, random_state=42, stratify=df['labels']
)

# --- 2. Build Vocabulary and Load GloVe Embeddings ---
# Build vocabulary
vocab = GloVe(name='6B', dim=100)

# Tokenize and create sequences
def text_to_sequence(text, vocab, max_len=128):
    tokens = text.lower().split()
    tokens = [vocab.stoi[t] if t in vocab.stoi else vocab.stoi['<unk>'] for t in tokens]
    return tokens[:max_len] + [0] * max(0, max_len - len(tokens))

X_train_seq = [text_to_sequence(t, vocab) for t in X_train]
X_test_seq = [text_to_sequence(t, vocab) for t in X_test]

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train_seq)
X_test_tensor = torch.tensor(X_test_seq)
y_train_tensor = torch.tensor(y_train.values)
y_test_tensor = torch.tensor(y_test.values)

# --- 3. Define the CNN Model ---
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_classes, filter_sizes, num_filters):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embedding_dim)) for fs in filter_sizes
        ])
        
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.embedding(x).unsqueeze(1)
        x = [torch.relu(conv(x)).squeeze(3) for conv in self.convs]
        x = [torch.max_pool1d(i, i.size(2)).squeeze(2) for i in x]
        x = self.dropout(torch.cat(x, 1))
        return self.fc(x)

# --- 4. Training Loop ---
model = TextCNN(len(vocab.stoi), 100, num_labels, [3, 4, 5], 100)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

print("Starting model training...")
for epoch in range(5):
    for texts, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} Loss: {loss.item():.4f}")
print("Training complete!")

# --- 5. Evaluation and Prediction ---
model.eval()
with torch.no_grad():
    outputs = model(X_test_tensor)
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == y_test_tensor).sum().item()
    accuracy = correct / len(y_test_tensor)
    print(f"Model Accuracy: {accuracy:.4f}")

# Example prediction
def predict_category(text, model, vocab, le):
    model.eval()
    with torch.no_grad():
        seq = text_to_sequence(text, vocab)
        tensor_seq = torch.tensor([seq])
        output = model(tensor_seq)
        _, predicted_idx = torch.max(output, 1)
        return le.inverse_transform(predicted_idx.numpy())[0]

example_text = "The new film about a superhero is already a hit at the box office."
prediction = predict_category(example_text, model, vocab, le)
print(f"The predicted category is: {prediction}")