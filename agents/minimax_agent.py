import math
import numpy as np
from agents.base_agent import BaseAgent


class MinimaxAgent(BaseAgent):
    def __init__(self, player_id, max_depth=None):
        super().__init__(player_id)
        self.max_depth = max_depth

    def select_action(self, env):
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            return None

        if len(legal_actions) == env.n * env.n:
            return (env.n*env.n) // 2

        best_score = -math.inf
        best_action = legal_actions[0]
        alpha = -math.inf
        beta = math.inf

        for action in legal_actions:
            row, col = divmod(action, env.n)
            env.board[row, col] = self.player_id
            score = self._minimax(
                env, depth=1, is_maximizing=False, alpha=alpha, beta=beta)
            env.board[row, col] = 0
            if score > best_score:
                best_score = score
                best_action = action

            alpha = max(alpha, best_score)
            if beta <= alpha:
                break

        return best_action

    def _minimax(self, env, depth, is_maximizing, alpha, beta):
        opponent_id = -self.player_id
        if env.check_winner(env.board, self.player_id):
            return 100 - depth
        if env.check_winner(env.board, opponent_id):
            return -100 + depth
        if env.is_board_full(env.board):
            return 0

        if self.max_depth is not None and depth >= self.max_depth:
            return self._heuristic_eval(env)

        legal_actions = env.get_legal_actions()

        if is_maximizing:
            max_eval = - math.inf
            for action in legal_actions:
                row, col = divmod(action, env.n)
                env.board[row, col] = self.player_id
                eval_score = self._minimax(env, depth+1, False, alpha, beta)
                env.board[row, col] = 0
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break

            return max_eval
        else:
            min_eval = math.inf
            for action in legal_actions:
                row, col = divmod(action, env.n)
                env.board[row, col] = opponent_id

                eval_score = self._minimax(env, depth + 1, True, alpha, beta)
                env.board[row, col] = 0

                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval

    def _heuristic_eval(self, env):
        my_marks = np.sum(env.board == self.player_id)
        opp_marks = np.sum(env.board == -self.player_id)
        return int(my_marks - opp_marks)
