import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor


# Download training data from open datasets.
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)

# Download test data from open datasets.
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)

from torch.utils.data import DataLoader

# Create data loaders.
batch_size = 64

# This wraps the data so we can loop through it easily
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in test_dataloader:
    print(f"Shape of X [Batch, Channels, Height, Width]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break



import matplotlib.pyplot as plt

# Define the labels (FashionMNIST just gives numbers 0-9, so we map them to names)
labels_map = {
    0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}

# Get a sample from the data
img, label = training_data[0]

# Show the image
plt.title(f"Label: {labels_map[label]}")
plt.imshow(img.squeeze(), cmap="gray")
plt.show()