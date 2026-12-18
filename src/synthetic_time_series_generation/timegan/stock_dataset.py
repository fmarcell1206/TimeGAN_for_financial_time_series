from torch.utils.data import Dataset
import torch

class StockDataset(Dataset):
    def __init__(self, data):
        super().__init__()
        self.data = torch.from_numpy(data).float()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]