from abc import ABC, abstractmethod


class BaseAgent(ABC):
    def __init__(self, player_id):
        self.player_id = player_id

    @abstractmethod
    def select_action(self, env):
        """
        Takes the environment instance and returns a legal action index (0 .. n^2 - 1).
        """
        pass
