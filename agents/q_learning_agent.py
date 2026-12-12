import random
from collections import defaultdict
from agents.base_agent import BaseAgent


class QLearningAgent(BaseAgent):
    def __init__(self, player_id, lr=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995):
        super().__init__(player_id)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = defaultdict(lambda: defaultdict(float))

    def get_q_value(self, state, action):
        return self.q_table[state][action]

    def select_action(self, env, training=True):
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            return None

        state = env.get_state()
        if training and random.random() < self.epsilon:
            return random.choice(legal_actions)
        q_values = [self.get_q_value(state, a)for a in legal_actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(
            legal_actions, q_values) if q == max_q]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_legal_actions, done):
        current_q = self.get_q_value(state, action)
        if done:
            target = reward
        else:
            if next_legal_actions:
                max_next_q = max([self.get_q_value(next_state, a)
                                 for a in next_legal_actions])
            else:
                max_next_q = 0.0
            target = reward + self.gamma*max_next_q

        self.q_table[state][action] = current_q + \
            self.lr * (target - current_q)

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(
                self.epsilon_min, self.epsilon * self.epsilon_decay)
