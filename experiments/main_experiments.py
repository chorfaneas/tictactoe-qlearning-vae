import os
from env.tictactoe_env import GeneralizedTicTacToe
from agents.random_agent import RandomAgent
from agents.minimax_agent import MinimaxAgent
from agents.q_learning_agent import QLearningAgent
from experiments.train_experiments import (
    train_agent_vs_opponent,
    train_self_play,
    save_q_table,
    plot_learning_curves,
)

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    env = GeneralizedTicTacToe(n=3, k=3)

    # -------------------------------------------------------------
    # 1. Train Q-Agent vs Random Opponent
    # -------------------------------------------------------------
    print("--- 1. Training Q-Agent vs Random Opponent ---")
    q_random = QLearningAgent(
        player_id=1, lr=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.9997)
    random_opp = RandomAgent(player_id=-1)
    hist_random = train_agent_vs_opponent(
        env, q_random, random_opp, total_episodes=15000, eval_interval=1000
    )
    save_q_table(q_random.q_table, "models/q_random.pkl")

    # -------------------------------------------------------------
    # 2. Train Q-Agent vs Minimax Opponent
    # -------------------------------------------------------------
    print("\n--- 2. Training Q-Agent vs Minimax Opponent ---")
    q_minimax = QLearningAgent(
        player_id=1, lr=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.9997)
    minimax_opp = MinimaxAgent(player_id=-1)
    hist_minimax = train_agent_vs_opponent(
        env, q_minimax, minimax_opp, total_episodes=15000, eval_interval=1000
    )
    save_q_table(q_minimax.q_table, "models/q_minimax.pkl")

    # -------------------------------------------------------------
    # 3. Train Q-Agent via Self-Play
    # -------------------------------------------------------------
    print("\n--- 3. Training Q-Agent via Self-Play ---")
    q_self = QLearningAgent(player_id=1, lr=0.1, gamma=0.95,
                            epsilon=1.0, epsilon_decay=0.9998)
    hist_self = train_self_play(
        env, q_self, total_episodes=25000, eval_opponent=minimax_opp, eval_interval=1000
    )
    save_q_table(q_self.q_table, "models/q_self.pkl")

    # -------------------------------------------------------------
    # 4. Plot Learning Curves
    # -------------------------------------------------------------
    histories_to_plot = {
        "vs Random": hist_random,
        "vs Minimax": hist_minimax,
        "Self-Play (eval vs Minimax)": hist_self,
    }
    plot_learning_curves(
        histories_to_plot,
        title="Q-Learning Performance Over Time",
        save_path="plots/q_learning_curves.png",
    )
