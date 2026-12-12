import random
from agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    def __init__(self, player_id):
        super().__init__(player_id)

    def select_action(self, env):
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            return None
        return random.choice(legal_actions)
