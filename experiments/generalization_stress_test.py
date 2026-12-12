import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from env.tictactoe_env import GeneralizedTicTacToe
from models.vae_model import BoardVAE
from dataset.board_dataset import is_board_valid, TicTacToeBoardDataset
from experiments.merge_and_finetune import load_q_table

def is_action_safe(board,action,player,n,k):
    temp_env = GeneralizedTicTacToe(n=n, k=k)
    b_copy = board.copy()
    row,col = divmod(action, n)
    b_copy[row,col] = player
    
    if temp_env.check_winner(board=b_copy, player=player):
        return True
    opponent = -player
    opp_legal_actions = temp_env.get_legal_actions(board = b_copy)
    for opp_act in opp_legal_actions:
        opp_row, opp_col = divmod(opp_act, n)
        b_copy[opp_row, opp_col] = opponent
        if temp_env.check_winner(board=b_copy, player=opponent):
            return False
        b_copy[opp_row, opp_col] = 0

    return True

def run_stress_test(num_samples=1000, k_neighbors=10, device="cpu"):
    with open("dataset_splits/board_splits.pkl", "rb") as f:
        data = pickle.load(f)
    n, k = data["n"], data["k"]

    with open("dataset_splits/q_visited_boards.pkl", "rb") as f:
        visited_boards_set = pickle.load(f)
        
    model = BoardVAE(n=n, latent_dim=8,hidden_dim =128).to(device)
    model.load_state_dict(torch.load("models/board_vae.pt", map_location=device))
    model.eval()
    q_table = load_q_table("models/q_self.pkl")
    visited_boards_list = list(visited_boards_set)
    visited_dataset = TicTacToeBoardDataset(visited_boards_list, n=n)
    visited_loader = DataLoader(visited_dataset, batch_size=256, shuffle=False)
    visited_latents = []
    with torch.no_grad():
        for batch in visited_loader:
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            visited_latents.append(mu.cpu().numpy())
    visited_latents = np.concatenate(visited_latents, axis=0)
    
    with torch.no_grad():
        z_samples = torch.randn(num_samples, model.latent_dim).to(device)
        logits = model.decode(z_samples)
        pred_classes = torch.argmax(logits, dim=1).cpu().numpy()
        
    valid_unseen_boards = []
    total_valid = 0
    for i in range(num_samples):
        b = np.zeros((n, n), dtype=int)
        flat = b.flatten()
        flat[pred_classes[i] == 0] = 1
        flat[pred_classes[i] == 1] = -1
        flat[pred_classes[i] == 2] = 0
        b = flat.reshape((n, n))

        if is_board_valid(b, n=n, k=k):
            total_valid += 1
            board_tuple = tuple(b.flatten())
            if board_tuple not in visited_boards_set:
                temp_env = GeneralizedTicTacToe(n=n, k=k)
                legal_acts = temp_env.get_legal_actions(board=b)
                if legal_acts and not temp_env.check_winner(b, 1) and not temp_env.check_winner(b, -1):
                    valid_unseen_boards.append(b)
                    
    acceptance_rate = (total_valid / num_samples) * 100
    print("=" * 65)
    print(f"Total Samples Generated: {num_samples}")
    print(f"Valid Samples: {total_valid} (Acceptance Rate: {acceptance_rate:.2f}%)")
    print(f"Valid Unseen Playable Boards: {len(valid_unseen_boards)}")
    print("=" * 65)

    if not valid_unseen_boards:
        print("No unseen valid playable boards found. Increase num_samples.")
        return
    
    baseline_safe_count = 0
    vae_safe_count = 0
    total_tested = len(valid_unseen_boards)
    temp_env = GeneralizedTicTacToe(n=n, k=k)
    for b in valid_unseen_boards:
        legal_actions = temp_env.get_legal_actions(board=b)
        current_p = 1 if np.sum(b == 1) == np.sum(b == -1) else -1
        # --- Agent 1: Baseline (Tabular Fallback -> Uniform Random) ---
        baseline_action = np.random.choice(legal_actions)
        if is_action_safe(b, baseline_action, current_p, n, k):
            baseline_safe_count += 1
        # --- Agent 2: VAE-based Latent k-NN ---
        b_tensor = TicTacToeBoardDataset([tuple(b.flatten())], n=n)[0].unsqueeze(0).to(device)
        with torch.no_grad():
            z_hat, _ = model.encode(b_tensor)
            z_hat = z_hat.cpu().numpy()[0]
        
        distances = np.linalg.norm(visited_latents - z_hat, axis=1)
        knn_indices = np.argsort(distances)[:k_neighbors]
        knn_distances = distances[knn_indices]
        sigma = np.median(knn_distances)
        sigma = max(sigma, 1e-5)
        weights = np.exp(-(knn_distances ** 2) / (sigma ** 2))
        weight_sum = np.sum(weights)
        approx_q = {}
        for a in legal_actions:
            weighted_q_sum = 0.0
            for idx, w in zip(knn_indices, weights):
                neighbor_tuple = visited_boards_list[idx]
                neighbor_state = (neighbor_tuple, current_p)
                q_val = q_table[neighbor_state].get(a, 0.0)
                weighted_q_sum += w * q_val
            approx_q[a] = weighted_q_sum / weight_sum
        max_q = max(approx_q.values())
        best_vae_actions = [a for a, q in approx_q.items() if q == max_q]
        vae_action = np.random.choice(best_vae_actions)
        if is_action_safe(b, vae_action, current_p, n, k):
            vae_safe_count += 1
            
    baseline_safe_rate = (baseline_safe_count / total_tested) * 100
    vae_safe_rate = (vae_safe_count / total_tested) * 100
    print("\n--- RESULTS SUMMARY (Question 2.4f) ---")
    print(f"{'Metric':<35} | {'Value':<15}")
    print("-" * 55)
    print(f"{'Total Generated Samples':<35} | {num_samples:<15}")
    print(f"{'Valid Decoded Samples':<35} | {total_valid:<15}")
    print(f"{'Unseen Test Boards Evaluated':<35} | {total_tested:<15}")
    print(f"{'Baseline Safe Action Rate':<35} | {baseline_safe_rate:.2f}%")
    print(f"{'VAE Latent k-NN Safe Action Rate':<35} | {vae_safe_rate:.2f}%")
    print("-" * 55)
    
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_stress_test(num_samples=1000, k_neighbors=10, device=device)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
    

    