from collections import defaultdict
import numpy as np

from Project_3.graphUtils import plot_res
from Project_3.soccer_env import SoccerEnv


class QLearningAgent(object):
    def __init__(self, alpha = 0.1, alpha_min = 0.0001, alpha_decay = 0.9999942435538359):
        self.Q = None
        self.alpha = alpha
        self.alpha_decay = alpha_decay
        self.alpha_min = alpha_min

        self.epsilon = 0.9
        self.epsilon_min = 0.001
        self.epsilon_decay = 0.9999931976283729

        self.gamma = 0.9
        self.env = SoccerEnv()

        self.errors = []
        self.mean_errors =[]

    def solve(self):
        """Create the Q table"""
        self.Q = defaultdict(lambda: [1 for i in range(env.action_space)])
        env = self.env
        n = 0
        number_of_steps = 0
        max_number_of_steps = 10 ** 6
        state_count = 0
        state_for_plot = ((0, 2), (0, 1), 1)
        abs_errors = [0]
        while number_of_steps < max_number_of_steps:
            n += 1
            state, state_b, player_with_ball = env.reset()
            while True:
                number_of_steps += 1
                previous_v = self.Q[state_for_plot][1]
                # Choose A for Player A using Epsilon greedy
                if np.random.random() < self.epsilon:
                    action = np.random.randint(env.action_space)
                else:
                    action = np.argmax(self.Q[(state, state_b, player_with_ball)])

                # Choose random action for player B
                action_b = np.random.randint(env.action_space)
                # Apply actions randomly
                player_a, player_b, terminated, player_with_ball_next_step = env.step(action, action_b)
                max_value = np.max(self.Q[(player_a.current_position, player_b.current_position, player_with_ball_next_step)])
                # Update Q value for current step
                self.Q[(state, state_b, player_with_ball)][action] = (1 - self.alpha) * self.Q[(state, state_b, player_with_ball)][action] +\
                                                   self.alpha * (player_a.rewards + (self.gamma * max_value))

                if state == (0, 2) and state_b == (0, 1) and action == 1 and player_with_ball:
                    state_count += 1
                    error = abs(self.Q[state_for_plot][action] - previous_v)
                    if error > 0.5:
                        error = 0.5

                    if error not in abs_errors[-1:]:
                        self.errors.append(error)
                        if number_of_steps % 2 == 0:
                            self.errors.append(error)
                        else:
                            self.errors.append(None)
                    else:
                        self.errors.append(None)

                    abs_errors.append(error)
                else:
                    error = None
                    self.errors.append(None)

                state = player_a.current_position
                state_b = player_b.current_position
                player_with_ball = player_with_ball_next_step

                if terminated:
                    break
                if number_of_steps % 10000 == 0:
                    print("Iteration: ", n, number_of_steps, error, player_a.rewards, self.alpha, self.Q[state_for_plot][1], state_count)

                self.alpha = self.alpha * self.alpha_decay if self.alpha > self.alpha_min else self.alpha_min

        print(max(abs_errors), min(abs_errors))
        return self.errors


q_agent = QLearningAgent()
err = q_agent.solve()
plot_res(err, 'Q-learner')
