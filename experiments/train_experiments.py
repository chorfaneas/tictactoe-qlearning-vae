import os
import pickle
import matplotlib.pyplot as plt
from collections import defaultdict
from env.tictactoe_env import GeneralizedTicTacToe
from agents.random_agent import RandomAgent
from agents.minimax_agent import MinimaxAgent
from agents.q_learning_agent import QLearningAgent


def evaluate_policy(env, q_agent, opponent, num_games=100):
    wins, draws, losses = 0, 0, 0
    for _ in range(num_games):
        env.reset()
        done = False
        if env.current_player != q_agent.player_id:
            opp_action = opponent.select_action(env)
            env.step(opp_action)

        while not done:
            action = q_agent.select_action(env, training=False)
            _, _, done, info = env.step(action)
            if done:
                break
            opp_action = opponent.select_action(env)
            _, _, done, info = env.step(opp_action)

        if info["winner"] == q_agent.player_id:
            wins += 1
        elif info["winner"] == 0:
            draws += 1
        else:
            losses += 1

    return wins/num_games, draws/num_games, losses/num_games


def train_agent_vs_opponent(env, q_agent, opponent, total_episodes=20000, eval_interval=1000, eval_games=100):
    history = {"episodes": [], "win_rate": [],
               "draw_rate": [], "loss_rate": []}

    for ep in range(1, total_episodes+1):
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

                r = - 1.0 if info["winner"] == opponent.player_id else 0.0
                q_agent.update(state, action, r,
                               next_state_agent, [], done=True)
                break

            next_legal = env.get_legal_actions()
            q_agent.update(state, action, 0.0, next_state_agent,
                           next_legal, done=False)
            state = next_state_agent

        q_agent.decay_epsilon()
        if ep % eval_interval == 0:
            w, d, l = evaluate_policy(
                env, q_agent, opponent, num_games=eval_games)
            history["episodes"].append(ep)
            history["win_rate"].append(w)
            history["draw_rate"].append(d)
            history["loss_rate"].append(l)
            print(
                f"[Ep {ep}/{total_episodes}] Win: {w:.2f} | Draw: {d:.2f} | Loss: {l:.2f} | Eps: {q_agent.epsilon:.3f}")

    return history


def train_self_play(env, q_agent, total_episodes=30000, eval_opponent=None, eval_interval=1000, eval_games=100):
    history = {"episodes": [], "win_rate": [],
               "draw_rate": [], "loss_rate": []}

    for ep in range(1, total_episodes + 1):
        env.reset()
        done = False
        last_move = {1: None, -1: None}

        while not done:
            current_p = env.current_player
            state = env.get_state()
            action = q_agent.select_action(env, training=True)
            _, reward, done, info = env.step(action)

            if done:
                win_reward = 1.0 if info["winner"] == current_p else 0.0
                q_agent.update(state, action, win_reward, None, [], done=True)
                opp_p = -current_p
                if last_move[opp_p] is not None:
                    prev_state, prev_action = last_move[opp_p]
                    loss_reward = -1.0 if info["winner"] == current_p else 0.0
                    q_agent.update(prev_state, prev_action,
                                   loss_reward, None, [], done=True)
                break

            opp_p = -current_p
            if last_move[opp_p] is not None:
                prev_state, prev_action = last_move[opp_p]
                legal_actions = env.get_legal_actions()
                q_agent.update(prev_state, prev_action, 0.0,
                               state, legal_actions, done=False)
                last_move[current_p] = (state, action)

        q_agent.decay_epsilon()

        if eval_opponent is not None and ep % eval_interval == 0:
            w, d, l = evaluate_policy(
                env, q_agent, eval_opponent, num_games=eval_games)
            history["episodes"].append(ep)
            history["win_rate"].append(w)
            history["draw_rate"].append(d)
            history["loss_rate"].append(l)
            print(
                f"[Self-Play Ep {ep}/{total_episodes}] Vs Eval Opponent -> Win: {w:.2f} | Draw: {d:.2f} | Loss: {l:.2f}")

    return history


def save_q_table(q_table, filepath):
    regular_dict = {k: dict(v)for k, v in q_table.items()}
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(regular_dict, f)
    print(f"Q-table saved successfully at: {filepath}")


def plot_learning_curves(histories, title, save_path="learning_curves.png"):
    """
    Plots win rate, draw rate, and loss rate across episodes.
    """
    plt.figure(figsize=(10, 6))
    for label, h in histories.items():
        plt.plot(h["episodes"], h["win_rate"], label=f"{label} (Wins)")
        plt.plot(h["episodes"], h["draw_rate"],
                 linestyle="--", label=f"{label} (Draws)")

    plt.xlabel("Episodes")
    plt.ylabel("Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Plot saved at: {save_path}")
    plt.close()
