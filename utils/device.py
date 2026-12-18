import torch

def get_device():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    return device

def main():
    get_device()

if __name__ == '__main__':
    main()