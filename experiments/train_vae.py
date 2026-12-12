import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader
from models.vae_model import BoardVAE, vae_loss_function
from dataset.board_dataset import TicTacToeBoardDataset, is_board_valid, decode_one_hot_board


def train_vae(model, train_loader, val_loader, epochs=60, lr=1e-3, beta=1.0, device="cpu"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float("inf")

    for epoch in range(1, epochs+1):
        model.train()
        train_recon, train_kl = 0.0, 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(batch)
            loss, recon, kl = vae_loss_function(
                logits, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            train_recon += recon.item()
            train_kl += kl.item()

        model.eval()
        val_recon = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits, mu, logvar = model(batch)
                _, recon, _ = vae_loss_function(
                    logits, batch, mu, logvar, beta=beta)
                val_recon += recon.item()
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Train Recon: {train_recon/len(train_loader.dataset):.2f} | "
                  f"KL: {train_kl/len(train_loader.dataset):.2f} | Val Recon: {val_recon/len(val_loader.dataset):.2f}")

    return model


def evaluate_reconstruction(model, test_loader, n, device="cpu"):
    model.eval()
    total_cells = 0
    correct_cells = 0
    exact_boards = 0
    total_boards = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits, _, _ = model(batch)
            preds = torch.argmax(logits, dim=1)  # (B, n*n)

            targets = torch.argmax(batch.view(-1, 3, n * n), dim=1)

            correct = (preds == targets)
            correct_cells += correct.sum().item()
            total_cells += targets.numel()

            exact_boards += (correct.sum(dim=1) == (n * n)).sum().item()
            total_boards += batch.size(0)

    cell_acc = (correct_cells / total_cells) * 100
    board_acc = (exact_boards / total_boards) * 100
    print(f"\n[2.3a Reconstruction Quality]")
    print(
        f"Per-cell Accuracy: {cell_acc:.2f}% | Exact Board Accuracy: {board_acc:.2f}%")
    return cell_acc, board_acc


def visualize_latent_space(model, raw_boards, n, device="cpu", save_path="plots/vae_pca.png"):
    model.eval()
    dataset = TicTacToeBoardDataset(raw_boards, n=n)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    all_mu = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            all_mu.append(mu.cpu().numpy())

    all_mu = np.concatenate(all_mu, axis=0)
    pca = PCA(n_components=2)
    latent_2d = pca.fit_transform(all_mu)
    occupied_counts = [np.sum(np.array(b) != 0) for b in raw_boards]

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1],
                          c=occupied_counts, cmap="viridis", alpha=0.7, s=15)
    plt.colorbar(scatter, label="Number of Occupied Cells")
    plt.title("2.3b: PCA Visualization of Latent Space")
    plt.xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"[2.3b] PCA plot saved at: {save_path}")
    plt.close()


def latent_interpolation(model, b1, b2, n, k, steps=5, device="cpu"):
    model.eval()
    t1 = TicTacToeBoardDataset([b1], n=n)[0].unsqueeze(0).to(device)
    t2 = TicTacToeBoardDataset([b2], n=n)[0].unsqueeze(0).to(device)

    with torch.no_grad():
        mu1, _ = model.encode(t1)
        mu2, _ = model.encode(t2)

        print(f"\n[2.3c Latent Interpolation]")
        for i, t in enumerate(np.linspace(0.0, 1.0, steps)):
            z_t = (1 - t) * mu1 + t * mu2
            logits = model.decode(z_t)
            pred_classes = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

            board = np.zeros((n, n), dtype=int)
            flat = board.flatten()
            flat[pred_classes == 0] = 1
            flat[pred_classes == 1] = -1
            flat[pred_classes == 2] = 0
            board = flat.reshape((n, n))

            valid = is_board_valid(board, n=n, k=k)
            print(
                f"Step t={t:.2f} | Valid: {valid} | Marks(X={np.sum(board==1)}, O={np.sum(board==-1)})")


def evaluate_prior_sampling(model, n, k, num_samples=1000, device="cpu"):
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim).to(device)
        logits = model.decode(z)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    valid_count = 0
    for i in range(num_samples):
        board = np.zeros((n, n), dtype=int)
        flat = board.flatten()
        flat[preds[i] == 0] = 1
        flat[preds[i] == 1] = -1
        flat[preds[i] == 2] = 0
        board = flat.reshape((n, n))

        if is_board_valid(board, n=n, k=k):
            valid_count += 1

    rate = (valid_count / num_samples) * 100
    print(f"\n[2.3d Prior Sampling]")
    print(
        f"Generated {num_samples} samples | Valid: {valid_count} | Validity Rate: {rate:.2f}%")
    return rate


if __name__ == "__main__":
    split_path = "dataset_splits/board_splits.pkl"
    with open(split_path, "rb") as f:
        data = pickle.load(f)

    n, k = data["n"], data["k"]
    train_boards = data["train"]
    val_boards = data["val"]
    test_boards = data["test"]

    train_ds = TicTacToeBoardDataset(train_boards, n=n)
    val_ds = TicTacToeBoardDataset(val_boards, n=n)
    test_ds = TicTacToeBoardDataset(test_boards, n=n)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BoardVAE(n=n, latent_dim=8, hidden_dim=128).to(device)

    print("--- Training Board VAE ---")
    train_vae(model, train_loader, val_loader, epochs=50,
              lr=1e-3, beta=0.8, device=device)

    evaluate_reconstruction(model, test_loader, n=n, device=device)
    visualize_latent_space(model, train_boards +
                           test_boards, n=n, device=device)
    latent_interpolation(
        model, test_boards[0], test_boards[-1], n=n, k=k, device=device)
    evaluate_prior_sampling(model, n=n, k=k, num_samples=1000, device=device)
    torch.save(model.state_dict(), "models/board_vae.pt")
    print("\nVAE weights saved successfully at: models/board_vae.pt")
