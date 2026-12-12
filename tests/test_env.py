from env.tictactoe_env import GeneralizedTicTacToe


def test_standard_3x3_win():
    env = GeneralizedTicTacToe(n=3, k=3)
    env.reset()
    env.step(0)
    env.step(3)
    env.step(1)
    env.step(4)
    _, reward, done, info = env.step(2)

    assert done is True
    assert info["winner"] == 1
    assert reward == 1.0
    print("test_standard_3x3_win passed.")


def test_diagonal_win_4x4():
    env = GeneralizedTicTacToe(n=4, k=3)
    env.reset()
    env.step(1)
    env.step(0)
    env.step(6)
    env.step(4)
    _, reward, done, info = env.step(11)

    assert done is True
    assert info["winner"] == 1
    assert reward == 1.0
    print("test_diagonal_win_4x4 passed.")


def test_draw():
    env = GeneralizedTicTacToe(n=3, k=3)
    env.reset()

    moves = [0, 1, 2, 4, 3, 5, 7, 6, 8]
    for move in moves[:-1]:
        env.step(move)
    _, reward, done, info = env.step(moves[-1])

    assert done is True
    assert info["winner"] == 0
    assert reward == 0.0
    print("test_draw passed.")


if __name__ == "__main__":
    test_standard_3x3_win()
    test_diagonal_win_4x4()
    test_draw()
