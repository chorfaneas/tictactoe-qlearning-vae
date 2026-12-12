from env.tictactoe_env import GeneralizedTicTacToe
from agents.random_agent import RandomAgent
from agents.q_learning_agent import QLearningAgent


def train_q_vs_opponent(env, q_agent, opponent, episodes=10000):
    for ep in range(episodes):
        state = env.reset()
        done = False
        if env.current_player != q_agent.player_id:
            opp_action = opponent.select_action(env)
            state, _, dane, _ = env.step(opp_action)

        while not done:
            action = q_agent.select_action(env, training=True)
            next_state_intermediate, reward, done, info = env.step(action)

            if done:
                agent_reward = 1.0 if info['winner'] == q_agent.player_id else 0.0
                q_agent.update(state, action, agent_reward,
                               next_state_intermediate, [], done=True)
                break

            opp_action = opponent.select_action(env)
            next_state_agent_turn, opp_reward, done, info = env.step(
                opp_action)

            if done:
                agent_reward = - \
                    1.0 if info['winner'] == opponent.player_id else 0.0
                q_agent.update(state, action, agent_reward,
                               next_state_agent_turn, [], done=True)
                break

            next_legal_actions = env.get_legal_actions()
            q_agent.update(state, action, 0.0, next_state_agent_turn,
                           next_legal_actions, done=False)
            state = next_state_agent_turn

        q_agent.decay_epsilon()


def evaluate_agent(env, q_agent, opponent, eval_episodes=500):
    results = {"win": 0, "draw": 0, "loss": 0}

    for _ in range(eval_episodes):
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
            results["win"] += 1
        elif info["winner"] == 0:
            results["draw"] += 1
        else:
            results["loss"] += 1

    win_rate = (results["win"] / eval_episodes) * 100
    draw_rate = (results["draw"] / eval_episodes) * 100
    loss_rate = (results["loss"] / eval_episodes) * 100
    print(f"Evaluation over {eval_episodes} games:")
    print(
        f"Wins: {win_rate:.1f}% | Draws: {draw_rate:.1f}% | Losses: {loss_rate:.1f}%")
    return results


if __name__ == "__main__":
    env = GeneralizedTicTacToe(n=3, k=3)
    q_agent = QLearningAgent(player_id=1, lr=0.1, gamma=0.95, epsilon=1.0)
    random_opponent = RandomAgent(player_id=-1)
    print("Training Q-Learning agent vs Random opponent...")
    train_q_vs_opponent(env, q_agent, random_opponent, episodes=10000)
    print("Evaluating trained policy...")
    results = evaluate_agent(env, q_agent, random_opponent, eval_episodes=1000)
    assert results["win"] + \
        results["draw"] > results["loss"], "Agent should outperform random opponent."
