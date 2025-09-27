import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from tqdm import tqdm
import argparse
#hyperparameters
learning_rate = 1e-3
batch_size =64
epochs=10
latent_dim = 128
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.Compose([
  transforms.Resize((256,256)),
  transforms.ToTensor(),
  transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

dataset = datasets.celeba.CelebA(root='./data', split='train', transform=transform, download=True)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=8)

print(next(iter(dataloader))[0].shape)  # Should print torch.Size([64, 3, 256, 256])
# Grab a single batch
# images, _ = next(iter(dataloader))          # shape: [64, 3, 256, 256]

# # Un‑normalize: (x * 0.5) + 0.5 converts back from [-1, 1] → [0, 1]
# unnorm = transforms.Normalize(mean=[-1, -1, -1], std=[2, 2, 2])  # inverse of the original Normalize
# images_unnorm = unnorm(images)

# # Make a grid (e.g., 8×8) and display
# grid = make_grid(images_unnorm, nrow=8, normalize=False)
# np_grid = grid.permute(1, 2, 0).numpy()  # HWC

# plt.figure(figsize=(10, 10))
# plt.imshow(np_grid)
# plt.axis('off')
# plt.title('Example CelebA images (256×256)')
# plt.show()

class VAE(nn.Module):
    def __init__(self, latent_dim=128, input_channels=3, input_size=256):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_size = input_size

        # -----------------
        # Encoder
        # -----------------
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, 4, 2, 1),   # 256 → 128
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),              # 128 → 64
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),             # 64 → 32
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),            # 32 → 16
            nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1),            # 16 → 8
            nn.ReLU()
        )
        # No Flatten inside `self.encoder`; we handle it in `encode()`

        # -----------------
        # Output spatial size after the conv stack
        # -----------------
        self.num_conv = 5                       # number of conv layers above
        self.outH = self.input_size // (2 ** self.num_conv)
        self.outW = self.outH
        self.enc_features = 512 * self.outH * self.outW

        # -----------------
        # FC layers to latent space
        # -----------------
        self.fc_mu = nn.Linear(self.enc_features, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_features, latent_dim)

        # -----------------
        # Decoder
        # -----------------
        self.fc_decode = nn.Linear(latent_dim, self.enc_features)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (512, self.outH, self.outW)),
            nn.ConvTranspose2d(512, 256, 4, 2, 1),  # 8 → 16
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 16 → 32
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # 32 → 64
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),    # 64 → 128
            nn.ReLU(),
            nn.ConvTranspose2d(32, input_channels, 4, 2, 1),  # 128 → 256
            nn.Tanh()  # output in [-1, 1]
        )

    # -----------------------------------------------------------------
    # Forward passes
    # -----------------------------------------------------------------
    def encode(self, x):
        h = self.encoder(x)               # shape: (N, 512, outH, outW)
        h = torch.flatten(h, start_dim=1) # shape: (N, 512*outH*outW)
        mu    = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # def decode(self, z):
    #     h = self.fc_decode(z)              # shape: (N, 512*outH*outW)
    #     h = h.view(-1, 512, self.outH, self.outW)
    #     return self.decoder(h)
    def decode(self, z):
        """
        z -> latent vector -> linear -> (N, 512*outH*outW)  
        The decoder's first layer `Unflatten` will convert that to
        (N, 512, outH, outW) automatically.
        """
        h = self.fc_decode(z)            # shape: (N, 512*outH*outW)
        # **no reshape** – Unflatten inside `self.decoder` handles it
        return self.decoder(h)
      
    def reconstruct(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z)

    def get_embeddings(self,x):
      embeddings= []
      for i in self.encoder:
        x = i(x)
        embeddings.append(x)
      # embeddings.append(self.reparameterize(*self.encode(x)))
      return embeddings
    
    def distance_to_embeddings(self, embedding, all_embeds_list):
      distances = []
      for embed in all_embeds_list:
        distances.append(torch.norm(embedding - embed, dim=1))
      return distances
mse_loss = nn.MSELoss(reduction='sum')   # sum over all pixels

def vae_loss(recon, x, mu, logvar, beta=1.0):
    """Standard VAE ELBO loss."""
    # Reconstruction term
    recon_loss = mse_loss(recon, x)
    # KL divergence between q(z|x) and N(0,I)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss, kl

model = VAE(latent_dim=latent_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
beta = 1.0          # weight of KL term (try 0.1 or 0.01 for annealing)
log_interval = 100  # steps

# train=False
# if train:
#   for epoch in range(1, epochs + 1):
#       model.train()
#       epoch_loss = 0.0
#       epoch_rec = 0.0
#       epoch_kl  = 0.0
      
#       pbar = tqdm(dataloader, desc=f'Epoch {epoch}/{epochs}', leave=False)
#       for batch_idx, (imgs, _) in enumerate(pbar):
#           imgs = imgs.to(device)          # shape: [B, 3, 256, 256]
          
#           optimizer.zero_grad()
#           mu, logvar = model.encode(imgs)
#           z = model.reparameterize(mu, logvar)
#           recon = model.decode(z)
          
#           loss, recon_loss, kl = vae_loss(recon, imgs, mu, logvar, beta)
#           loss.backward()
#           optimizer.step()
          
#           epoch_loss += loss.item()
#           epoch_rec  += recon_loss.item()
#           epoch_kl   += kl.item()
          
#           if (batch_idx + 1) % log_interval == 0:
#               pbar.set_postfix({
#                   'loss': f'{loss.item()/imgs.size(0):.4f}',
#                   'rec':  f'{recon_loss.item()/imgs.size(0):.4f}',
#                   'kl':   f'{kl.item()/imgs.size(0):.4f}'
#               })
      
#       avg_loss = epoch_loss / len(dataloader.dataset)
#       avg_rec  = epoch_rec  / len(dataloader.dataset)
#       avg_kl   = epoch_kl   / len(dataloader.dataset)
      
#       print(f'\n=== Epoch {epoch} ===')
#       print(f'Avg loss: {avg_loss:.4f} | Recon: {avg_rec:.4f} | KL: {avg_kl:.4f}\n')
      
#       # (Optional) checkpoint
#       torch.save({
#           'epoch': epoch,
#           'model_state_dict': model.state_dict(),
#           'optimizer_state_dict': optimizer.state_dict(),
#           'loss': avg_loss
#       }, f'./facial-recognition/checkpoints/checkpoint_epoch_{epoch}.pth')
model.load_state_dict(torch.load('./facial-recognition/checkpoints/checkpoint_epoch_10.pth')['model_state_dict'])
test_dataset = datasets.celeba.CelebA(root='./data', split='test', transform=transform, download=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=8)

test_image = next(iter(test_dataloader))[0].to(device)  # shape: [B, 3, 256, 256]
model.eval()
with torch.no_grad():
    recon_image = model.reconstruct(test_image)
# Un‑normalize for display
unnorm = transforms.Normalize(mean=[-1, -1, -1], std=[2, 2, 2])
test_image_unnorm = unnorm(test_image)
recon_image_unnorm = unnorm(recon_image)
# Make grids
test_grid = make_grid(test_image_unnorm, nrow=8, normalize=False)
recon_grid = make_grid(recon_image_unnorm, nrow=8, normalize=False)
# Convert to numpy
np_test = test_grid.permute(1, 2, 0).cpu().numpy()  # HWC
np_recon = recon_grid.permute(1, 2, 0).cpu().numpy()  # HWC  
# Plot side-by-side
plt.figure(figsize=(20, 10))
plt.subplot(1, 2, 1)
plt.imshow(np_test)
plt.axis('off')
plt.title('Original Test Images', fontsize=16)
plt.subplot(1, 2, 2)
plt.imshow(np_recon)
plt.axis('off')
plt.title('Reconstructed Images', fontsize=16)
plt.show()
test_image_embed = next(iter(test_dataloader))[0].to(device)  # shape: [B, 3, 256, 256]
print(test_image_embed.shape)
test_embedding = model.get_embeddings(test_image_embed)
# print(model.encoder[0](test_image_embed).shape)  # Example: output of first conv layer
# embeddings=[]
# for i in model.encoder:
#   test_image_embed = i(test_image_embed)
#   embeddings.append(test_image_embed)

# print(embeddings)
# print(test_embedding)
embeddings =[]
for i in range(next(iter(test_dataloader))[0].shape[0]):
  embeddings.append(model.get_embeddings(test_image_embed[i].unsqueeze(0)))
print(f'got embeddings {len(embeddings)}')
print("calculating distance from test embedding to first embedding: ")
distances = model.distance_to_embeddings(test_embedding[-1][0].unsqueeze(0), [embeddings[i][-1][0].unsqueeze(0) for i in range(len(embeddings))])
# print(distances)


test_image = test_dataloader.dataset[1][0].unsqueeze(0).to(device)  # shape: [1, 3, 256, 256]
print(test_image.shape)
distances = model.distance_to_embeddings(model.get_embeddings(test_image)[-1][0].unsqueeze(0), [embeddings[i][-1][0].unsqueeze(0) for i in range(len(embeddings))])
print(distances)