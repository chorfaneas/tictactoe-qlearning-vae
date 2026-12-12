import torch
import torch.nn as nn
import torch.nn.functional as F


class BoardVAE(nn.Module):
    def __init__(self, n=3, latent_dim=8, hidden_dim=128):
        super().__init__()
        self.n = n
        self.latent_dim = latent_dim
        self.input_dim = dim = 3*n*n

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        logits = self.decoder(z)
        return logits.view(-1, 3, self.n*self.n)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar


def vae_loss_function(logits, x, mu, logvar, beta=1.0):
    batch_size = x.size(0)
    n_cells = logits.size(2)
    x_reshaped = x.view(batch_size, 3, n_cells)
    targets = torch.argmax(x_reshaped, dim=1)
    recon_loss = F.cross_entropy(logits, targets, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss
