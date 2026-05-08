"""
=============================================================
Baseline Models - Sentiment Analysis
Môn: Text Mining
Models: RNN, LSTM (PyTorch)
Evaluate: Accuracy, Precision, Recall, F1-Score
=============================================================
"""
import numpy as np
import pickle
import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"PyTorch version: {torch.__version__}", flush=True)
print(f"Device: {DEVICE}", flush=True)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = 'model_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====== LOAD PIPELINE DATA ======
print("\n" + "=" * 60)
print("LOADING PIPELINE DATA")
print("=" * 60)
with open('pipeline_output/pipeline_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = torch.LongTensor(data['X_train'])
y_train = torch.FloatTensor(data['y_train'])
X_val = torch.LongTensor(data['X_val'])
y_val = torch.FloatTensor(data['y_val'])
X_test = torch.LongTensor(data['X_test'])
y_test = torch.FloatTensor(data['y_test'])
VOCAB_SIZE = data['vocab_size']
MAX_LEN = data['max_len']

print(f"VOCAB_SIZE: {VOCAB_SIZE}")
print(f"MAX_LEN: {MAX_LEN}")
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# DataLoaders
BATCH_SIZE = 64
train_ds = TensorDataset(X_train, y_train)
val_ds = TensorDataset(X_val, y_val)
test_ds = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)


# ====== MODEL DEFINITIONS ======

class SimpleRNN(nn.Module):
    """Baseline RNN model"""
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, output_dim=1, 
                 n_layers=1, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers=n_layers, 
                          batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        embedded = self.dropout(self.embedding(x))  # (batch, seq_len, embed_dim)
        output, hidden = self.rnn(embedded)          # hidden: (n_layers, batch, hidden_dim)
        hidden = hidden[-1]                          # Take last layer
        hidden = self.dropout(hidden)
        return self.fc(hidden).squeeze(1)


class LSTMModel(nn.Module):
    """Baseline LSTM model"""
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, output_dim=1, 
                 n_layers=2, dropout=0.3, bidirectional=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=n_layers,
                           batch_first=True, dropout=dropout if n_layers > 1 else 0,
                           bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        
        direction_factor = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * direction_factor, output_dim)
    
    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        output, (hidden, cell) = self.lstm(embedded)
        
        # Concatenate forward and backward hidden states
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        
        hidden = self.dropout(hidden)
        return self.fc(hidden).squeeze(1)


# ====== TRAINING FUNCTION ======
def train_model(model, train_loader, val_loader, model_name, epochs=15, lr=0.001):
    """Train and evaluate a model"""
    print(f"\n{'='*60}", flush=True)
    print(f"TRAINING: {model_name}", flush=True)
    print(f"{'='*60}", flush=True)
    
    model = model.to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(epochs):
        # Training
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            preds = (torch.sigmoid(output) > 0.5).float()
            correct += (preds == batch_y).sum().item()
            total += len(batch_y)
        
        train_loss = epoch_loss / len(train_loader)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                output = model(batch_x)
                loss = criterion(output, batch_y)
                val_loss += loss.item()
                preds = (torch.sigmoid(output) > 0.5).float()
                correct += (preds == batch_y).sum().item()
                total += len(batch_y)
        
        val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}", flush=True)
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Save training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(train_losses, label='Train Loss', color='#3498db', linewidth=2)
    axes[0].plot(val_losses, label='Val Loss', color='#e74c3c', linewidth=2)
    axes[0].set_title(f'{model_name} - Loss Curves', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(train_accs, label='Train Acc', color='#3498db', linewidth=2)
    axes[1].plot(val_accs, label='Val Acc', color='#e74c3c', linewidth=2)
    axes[1].set_title(f'{model_name} - Accuracy Curves', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/{model_name}_training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {OUTPUT_DIR}/{model_name}_training_curves.png")
    
    return model, {'train_losses': train_losses, 'val_losses': val_losses,
                   'train_accs': train_accs, 'val_accs': val_accs}


# ====== EVALUATION FUNCTION ======
def evaluate_model(model, test_loader, model_name):
    """Full evaluation with metrics and confusion matrix"""
    print(f"\n{'='*60}")
    print(f"EVALUATING: {model_name}")
    print(f"{'='*60}")
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            output = model(batch_x)
            preds = (torch.sigmoid(output) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='binary')
    rec = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    print(f"\n  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    print(f"\nClassification Report:")
    report = classification_report(all_labels, all_preds, target_names=['Negative', 'Positive'])
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'], 
                yticklabels=['Negative', 'Positive'],
                ax=ax, linewidths=0.5)
    ax.set_title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/{model_name}_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {OUTPUT_DIR}/{model_name}_confusion_matrix.png")
    
    return {
        'model_name': model_name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'confusion_matrix': cm
    }


# ====== TRAIN & EVALUATE ALL MODELS ======
print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

results = []

# 1. Simple RNN
rnn_model = SimpleRNN(VOCAB_SIZE, embed_dim=128, hidden_dim=128, n_layers=1, dropout=0.3)
print(f"\nRNN Parameters: {sum(p.numel() for p in rnn_model.parameters()):,}", flush=True)
rnn_model, rnn_history = train_model(rnn_model, train_loader, val_loader, 'SimpleRNN', epochs=5)
rnn_result = evaluate_model(rnn_model, test_loader, 'SimpleRNN')
results.append(rnn_result)

# 2. LSTM (Bidirectional)
lstm_model = LSTMModel(VOCAB_SIZE, embed_dim=128, hidden_dim=128, n_layers=2, dropout=0.3, bidirectional=True)
print(f"\nBiLSTM Parameters: {sum(p.numel() for p in lstm_model.parameters()):,}", flush=True)
lstm_model, lstm_history = train_model(lstm_model, train_loader, val_loader, 'BiLSTM', epochs=5)
lstm_result = evaluate_model(lstm_model, test_loader, 'BiLSTM')
results.append(lstm_result)

# ====== COMPARISON TABLE ======
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 63)
for r in results:
    print(f"{r['model_name']:<15} {r['accuracy']:<12.4f} {r['precision']:<12.4f} "
          f"{r['recall']:<12.4f} {r['f1_score']:<12.4f}")

# Comparison bar chart
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['accuracy', 'precision', 'recall', 'f1_score']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.3

for i, r in enumerate(results):
    values = [r[m] for m in metrics]
    bars = ax.bar(x + i * width, values, width, label=r['model_name'], 
                  edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xticks(x + width / 2)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison - Evaluation Metrics', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n[SAVED] {OUTPUT_DIR}/model_comparison.png")

# Save models
torch.save(rnn_model.state_dict(), f'{OUTPUT_DIR}/rnn_model.pt')
torch.save(lstm_model.state_dict(), f'{OUTPUT_DIR}/lstm_model.pt')
print(f"[SAVED] {OUTPUT_DIR}/rnn_model.pt")
print(f"[SAVED] {OUTPUT_DIR}/lstm_model.pt")

# Save results
with open(f'{OUTPUT_DIR}/results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("\n" + "=" * 60)
print("ALL MODELS TRAINED AND EVALUATED SUCCESSFULLY!")
print("=" * 60)
