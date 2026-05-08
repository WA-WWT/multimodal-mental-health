```python
import torch
import torch.nn as nn

class MiniSTAG(nn.Module):
    def __init__(self):
        super().__init__()
        self.tcn = nn.Conv1d(8, 64, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(64, 32, bidirectional=True)
        self.attention = nn.Linear(64, 1)
        self.fc = nn.Linear(64, 3)

    def forward(self, x):
        return self.fc(x)

if __name__ == "__main__":
    model = MiniSTAG()
    print("Model initialized successfully")