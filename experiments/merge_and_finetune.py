import os
import pickle
from collections import defaultdict
from env.tictactoe_env import GeneralizedTicTacToe
from agents.random_agent import RandomAgent
from agents.minimax_agent import MinimaxAgent
from agents.q_learning_agent import QLearningAgent
from experiments.train_experiments import evaluate_policy, save_q_table


def load_q_table(filepath):
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    q_table = defaultdict(lambda: defaultdict(float))
    for state, actions in data.items():
        for action, q_val in actions.items():
            q_table[state][action] = q_val
    return q_table


def merge_q_tables(tables, mode="average"):
    merged_q = defaultdict(lambda: defaultdict(float))
    all_states = set()
    for t in tables:
        all_states.update(t.keys())

    for s in all_states:
        all_actions = set()
        for t in tables:
            if s in t:
                all_actions.update(t[s].keys())

        for a in all_actions:
            vals = [t[s][a] for t in tables if s in t and a in t[s]]
            if mode == "average":
                merged_q[s][a] = sum(vals) / len(vals)
            elif mode == "max":
                merged_q[s][a] = max(vals)
            else:
                raise ValueError(f"Unknown merge mode: {mode}")

    return merged_q


def fine_tune_round_robin(env, q_agent, opponents, total_episodes=6000):
    num_opponents = len(opponents)
    for ep in range(1, total_episodes + 1):
        opponent = opponents[(ep - 1) % num_opponents]

        env.reset()
        done = False

        if env.current_player != q_agent.player_id:
            opp_action = opponent.select_action(env)
            env.step(opp_action)

        state = env.get_state()

        while not done:
            action = q_agent.select_action(env, training=True)
            next_state_temp, reward, done, info = env.step(action)

            if done:
                r = 1.0 if info["winner"] == q_agent.player_id else 0.0
                q_agent.update(state, action, r,
                               next_state_temp, [], done=True)
                break

            opp_action = opponent.select_action(env)
            next_state_agent, opp_reward, done, info = env.step(opp_action)

            if done:
                r = -1.0 if info["winner"] == opponent.player_id else 0.0
                q_agent.update(state, action, r,
                               next_state_agent, [], done=True)
                break

            next_legal = env.get_legal_actions()
            q_agent.update(state, action, 0.0, next_state_agent,
                           next_legal, done=False)
            state = next_state_agent

        q_agent.decay_epsilon()


if __name__ == "__main__":
    env = GeneralizedTicTacToe(n=3, k=3)
    random_opp = RandomAgent(player_id=-1)
    minimax_opp = MinimaxAgent(player_id=-1)

    print("Loading individual Q-tables...")
    q_rand_table = load_q_table("models/q_random.pkl")
    q_mini_table = load_q_table("models/q_minimax.pkl")
    q_self_table = load_q_table("models/q_self.pkl")

    tables = [q_rand_table, q_mini_table, q_self_table]

    # --- Strategy A: Average Merging ---
    print("\n--- Strategy A: Average Merging ---")
    merged_avg = merge_q_tables(tables, mode="average")
    agent_avg = QLearningAgent(player_id=1, epsilon=0.0)
    agent_avg.q_table = merged_avg

    w_rnd, d_rnd, l_rnd = evaluate_policy(
        env, agent_avg, random_opp, num_games=500)
    w_min, d_min, l_min = evaluate_policy(
        env, agent_avg, minimax_opp, num_games=500)
    print(
        f"Merged (Average) vs Random -> Win: {w_rnd:.1%}, Draw: {d_rnd:.1%}, Loss: {l_rnd:.1%}")
    print(
        f"Merged (Average) vs Minimax -> Win: {w_min:.1%}, Draw: {d_min:.1%}, Loss: {l_min:.1%}")

    # --- Strategy B: Max Merging ---
    print("\n--- Strategy B: Max Merging ---")
    merged_max = merge_q_tables(tables, mode="max")
    agent_max = QLearningAgent(player_id=1, epsilon=0.0)
    agent_max.q_table = merged_max

    w_rnd, d_rnd, l_rnd = evaluate_policy(
        env, agent_max, random_opp, num_games=500)
    w_min, d_min, l_min = evaluate_policy(
        env, agent_max, minimax_opp, num_games=500)
    print(
        f"Merged (Max) vs Random -> Win: {w_rnd:.1%}, Draw: {d_rnd:.1%}, Loss: {l_rnd:.1%}")
    print(
        f"Merged (Max) vs Minimax -> Win: {w_min:.1%}, Draw: {d_min:.1%}, Loss: {l_min:.1%}")

    # --- Fine-Tuning via Round-Robin ---
    print("\n--- Fine-Tuning Merged Table via Round-Robin ---")
    fine_tune_agent = QLearningAgent(
        player_id=1,
        lr=0.05,
        gamma=0.95,
        epsilon=0.2,
        epsilon_min=0.02,
        epsilon_decay=0.999
    )
    fine_tune_agent.q_table = merged_avg
    opponents = [random_opp, minimax_opp]

    fine_tune_round_robin(env, fine_tune_agent, opponents, total_episodes=6000)

    w_rnd, d_rnd, l_rnd = evaluate_policy(
        env, fine_tune_agent, random_opp, num_games=500)
    w_min, d_min, l_min = evaluate_policy(
        env, fine_tune_agent, minimax_opp, num_games=500)
    print(
        f"Post-Finetune vs Random -> Win: {w_rnd:.1%}, Draw: {d_rnd:.1%}, Loss: {l_rnd:.1%}")
    print(
        f"Post-Finetune vs Minimax -> Win: {w_min:.1%}, Draw: {d_min:.1%}, Loss: {l_min:.1%}")

    save_q_table(fine_tune_agent.q_table, "models/q_finetuned.pkl")
