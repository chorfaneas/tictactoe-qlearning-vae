import os
import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from env.tictactoe_env import GeneralizedTicTacToe
from agents.random_agent import RandomAgent
from agents.minimax_agent import MinimaxAgent
from experiments.merge_and_finetune import load_q_table


def is_board_valid(board, n, k):
    count_x = np.sum(board == 1)
    count_o = np.sum(board == -1)

    if not (count_x == count_o or count_x == count_o + 1):
        return False

    temp_env = GeneralizedTicTacToe(n=n, k=k)
    x_won = temp_env.check_winner(board=board, player=1)
    o_won = temp_env.check_winner(board=board, player=-1)

    if x_won and o_won:
        return False
    if x_won and count_x != count_o + 1:
        return False
    if o_won and count_x != count_o:
        return False

    return True


def encode_board_one_hot(board):
    n = board.shape[0]
    one_hot = np.zeros((3, n, n), dtype=np.float32)
    one_hot[0] = (board == 1).astype(np.float32)
    one_hot[1] = (board == -1).astype(np.float32)
    one_hot[2] = (board == 0).astype(np.float32)
    return one_hot


def decode_one_hot_board(encoded_board):
    if len(encoded_board.shape) == 1:
        n = int(np.sqrt(encoded_board.shape[0]//3))
        encoded_board = encoded_board.reshape((3, n, n))

    channel_idx = np.argmax(encoded_board, axis=0)
    board = np.zeros_like(channel_idx, dtype=int)
    board[channel_idx == 0] = 1
    board[channel_idx == 1] = -1
    board[channel_idx == 2] = 0
    return board


def collect_unique_states(n=3, k=3, num_episodes=15000):
    env = GeneralizedTicTacToe(n=n, k=k)
    unique_boards = set()
    unique_boards.add(tuple(np.zeros(n*n, dtype=int)))

    opponents = [
        (RandomAgent(player_id=1), RandomAgent(player_id=-1)),
        (RandomAgent(player_id=1), MinimaxAgent(player_id=-1, max_depth=4)),
        (MinimaxAgent(player_id=1, max_depth=4), RandomAgent(player_id=-1))
    ]
    for ep in range(num_episodes):
        p1, p2 = opponents[ep % len(opponents)]
        env.reset()
        done = False

        while not done:
            curr_agent = p1 if env.current_player == 1 else p2
            action = curr_agent.select_action(env)
            next_state, reward, done, info = env.step(action)
            flat_board = tuple(env.board.flatten())
            if is_board_valid(env.board, n=n, k=k):
                unique_boards.add(flat_board)

    print(f"Total unique valid states collected: {len(unique_boards)}")
    return list(unique_boards)


class TicTacToeBoardDataset(Dataset):
    def __init__(self, board_list, n=3):
        self.n = n
        self.encoded_data = []
        for b_tuple in board_list:
            b_arr = np.array(b_tuple, dtype=int).reshape((n, n))
            one_hot = encode_board_one_hot(b_arr).flatten()
            self.encoded_data.append(one_hot)

        self.encoded_data = torch.tensor(
            np.array(self.encoded_data), dtype=torch.float32)

    def __len__(self):
        return len(self.encoded_data)

    def __getitem__(self, idx):
        return self.encoded_data[idx]


def prepare_and_save_dataset(n=3, k=3, output_dir="dataset_splits"):
    os.makedirs(output_dir, exist_ok=True)

    all_boards = collect_unique_states(n=n, k=k, num_episodes=20000)
    random.seed(42)
    random.shuffle(all_boards)

    total = len(all_boards)
    train_end = int(0.70 * total)
    val_end = int(0.85 * total)

    train_boards = all_boards[:train_end]
    val_boards = all_boards[train_end:val_end]
    test_boards = all_boards[val_end:]

    print(
        f"Dataset Split: Train={len(train_boards)}, Val={len(val_boards)}, Test={len(test_boards)}")

    splits = {
        "train": train_boards,
        "val": val_boards,
        "test": test_boards,
        "n": n,
        "k": k,
    }

    with open(os.path.join(output_dir, "board_splits.pkl"), "wb") as f:
        pickle.dump(splits, f)
    print(f"Dataset successfully saved in '{output_dir}/board_splits.pkl'")
    q_path = "models/q_self.pkl"
    if os.path.exists(q_path):
        q_table = load_q_table(q_path)
        visited_boards = set(state[0] for state in q_table.keys())
        with open(os.path.join(output_dir, "q_visited_boards.pkl"), "wb") as f:
            pickle.dump(visited_boards, f)
        print(
            f"Extracted {len(visited_boards)} visited training states from '{q_path}'.")


if __name__ == "__main__":
    prepare_and_save_dataset(n=3, k=3)
