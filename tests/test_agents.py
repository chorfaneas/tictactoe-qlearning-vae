from env.tictactoe_env import GeneralizedTicTacToe
from agents.random_agent import RandomAgent
from agents.minimax_agent import MinimaxAgent


def test_minimax_immediate_win():
    env = GeneralizedTicTacToe(n=3, k=3)
    env.reset()
    env.board[0, 0] = 1
    env.board[0, 1] = 1
    env.board[1, 0] = -1
    env.board[1, 1] = -1
    agent = MinimaxAgent(player_id=1)
    action = agent.select_action(env)
    assert action == 2, f"Expected winning action 2, got {action}"
    print("test_minimax_immediate_win passed!")


def test_minimax_immediate_block():
    env = GeneralizedTicTacToe(n=3, k=3)
    env.reset()
    env.board[0, 0] = 1
    env.board[0, 1] = 1
    env.board[2, 2] = -1

    agent = MinimaxAgent(player_id=-1)
    action = agent.select_action(env)
    assert action == 2, f"Expected blocking action 2, got {action}"
    print("test_minimax_immediate_block passed!")


def test_minimax_vs_minimax_draw():
    env = GeneralizedTicTacToe(n=3, k=3)
    env.reset()

    p1 = MinimaxAgent(player_id=1)
    p2 = MinimaxAgent(player_id=-1)

    while not env.done:
        current_agent = p1 if env.current_player == 1 else p2
        action = current_agent.select_action(env)
        env.step(action)

    assert env.winner == 0, f"Expected draw between Minimax agents, got winner: {env.winner}"
    print("test_minimax_vs_minimax_draw passed!")


if __name__ == "__main__":
    test_minimax_immediate_win()
    test_minimax_immediate_block()
    test_minimax_vs_minimax_draw()
