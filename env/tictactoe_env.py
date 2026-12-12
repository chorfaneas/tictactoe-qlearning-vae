import numpy as np


class GeneralizedTicTacToe:

    def __init__(self, n=3, k=3):

        self.n = n
        self.k = k
        self.reset()

    def reset(self):

        self.board = np.zeros((self.n, self.n), dtype=int)
        self.current_player = 1
        self.done = False
        self.winner = 0
        return self.get_state()

    def get_state(self):

        return (tuple(self.board.flatten()), self.current_player)

    def get_legal_actions(self, board=None):

        b = self.board if board is None else board
        return [idx for idx, cell in enumerate(b.flatten()) if cell == 0]

    def _check_line(self, sequence, player):

        count = 0
        for val in sequence:
            if val == player:
                count += 1
                if count == self.k:
                    return True
            else:
                count = 0
        return False

    def check_winner(self, board=None, player=None):

        b = self.board if board is None else board
        p = self.current_player if player is None else player

        for row in range(self.n):
            if self._check_line(b[row, :], p):
                return True

        for col in range(self.n):
            if self._check_line(b[:, col], p):
                return True

        for d in range(-(self.n - self.k), self.n - self.k + 1):
            diag = np.diagonal(b, offset=d)
            if (len(diag) >= self.k and self._check_line(diag, p)):
                return True

        flipped_b = np.fliplr(b)
        for d in range(-(self.n-self.k), self.n - self.k + 1):
            diag = np.diagonal(flipped_b, offset=d)
            if (len(diag)) >= self.k and self._check_line(diag, p):
                return True

        return False

    def is_board_full(self, board=None):

        b = self.board if board is None else board
        return not np.any(b == 0)

    def step(self, action):

        if self.done:
            raise ValueError("Game is over")

        row, col = divmod(action, self.n)
        if self.board[row, col] != 0:
            raise ValueError(f"Invalid move in cell ({row}, {col}.")

        self.board[row, col] = self.current_player

        if self.check_winner(self.board, self.current_player):
            self.done = True
            self.winner = self.current_player
            reward = 1.0
        elif self.is_board_full(self.board):
            self.done = True
            self.winner = 0
            reward = 0.0
        else:
            reward = 0.0
            self.current_player = -self.current_player

        return self.get_state(), reward, self.done, {"winner": self.winner}
