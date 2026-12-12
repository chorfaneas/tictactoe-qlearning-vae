from env.tictactoe_env import GeneralizedTicTacToe
from agents.minimax_agent import MinimaxAgent
from agents.q_learning_agent import QLearningAgent
from experiments.train_experiments import train_agent_vs_opponent, evaluate_policy


def run_hyperparameter_grid():
    env = GeneralizedTicTacToe(n=3, k=3)
    opponent = MinimaxAgent(player_id=-1)

    learning_rates = [0.01, 0.1, 0.5]
    discount_factors = [0.8, 0.95, 1.0]
    episodes = 8000

    print("=" * 65)
    print(f"{'Alpha':<8} | {'Gamma':<8} | {'Win%':<8} | {'Draw%':<8} | {'Loss%':<8}")
    print("=" * 65)

    for lr in learning_rates:
        for gamma in discount_factors:
            agent = QLearningAgent(
                player_id=1,
                lr=lr,
                gamma=gamma,
                epsilon=1.0,
                epsilon_decay=0.9995
            )
            train_agent_vs_opponent(
                env, agent, opponent, total_episodes=episodes, eval_interval=episodes + 1
            )
            w, d, l = evaluate_policy(env, agent, opponent, num_games=300)
            print(
                f"{lr:<8.2f} | {gamma:<8.2f} | {w*100:<7.1f}% | {d*100:<7.1f}% | {l*100:<7.1f}%")

    print("=" * 65)


if __name__ == "__main__":
    run_hyperparameter_grid()
