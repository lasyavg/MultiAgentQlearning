import json
from collections import defaultdict
import numpy as np

from Project_3.graphUtils import plot_res
from Project_3.soccer_env import SoccerEnv


class FriendQLearningAgent(object):
    def __init__(self, alpha = 0.1, alpha_decay = 0.9999942470415404):
        self.Q = None
        self.alpha_min = 0.001
        self.gamma = 0.9
        self.alpha = alpha
        self.alpha_decay = 0.9999942435538359
        self.epsilon = 0.1
        self.epsilon_min = 0.001
        self.epsilon_decay = 0.9999953948404178
        self.start_states = [[[(0, 2), (0, 1)], [[(0, 0), (1, 0)], [(0, 3), (1, 3)]]]]
        self.env = SoccerEnv(self.start_states)

        self.errors = []

    def solve(self):
        """Create the Q table"""
        self.Q = defaultdict(lambda: np.ones((env.action_space, env.action_space)))
        self.Q_B = defaultdict(lambda: np.ones((env.action_space, env.action_space)))
        env = self.env
        n = 0
        number_of_steps = 0
        max_number_of_steps = 10 ** 6
        state_count = 0
        state_for_plot = ((0, 2), (0, 1) ,1)
        action_south = 1
        action_stick = 4

        while number_of_steps < max_number_of_steps:
            n += 1
            state, state_b, player_with_ball = env.reset()
            while True:
                number_of_steps += 1
                previous_value = self.Q[state_for_plot][action_south][action_stick]

                # Chose actions randomly
                action = np.random.randint(env.action_space)
                if np.random.random() < self.epsilon:
                    action_b = np.random.randint(env.action_space)
                else:
                    action_b = np.unravel_index(self.Q[(state, state_b, player_with_ball)].argmax(), self.Q[(state, state_b, player_with_ball)].shape)[1]

                # Apply actions randomly
                player_a, player_b, terminated, player_with_ball_next_step = env.step(action, action_b)
                # After actions are taken
                # Get max value for next state
                max_value = np.amax(self.Q[player_a.current_position, player_b.current_position, player_with_ball_next_step])
                # Update value of current step
                self.Q[(state, state_b, player_with_ball)][action][action_b] = (1 - self.alpha) * \
                                                    self.Q[(state, state_b, player_with_ball)][action][action_b] + \
                                                    self.alpha * (player_a.rewards + self.gamma * max_value )

                self.Q_B[(state, state_b, player_with_ball)][action_b][action] = (1 - self.alpha) * \
                                                                               self.Q_B[(state, state_b, player_with_ball)][action_b][action] + \
                                                                               self.alpha * (player_b.rewards + self.gamma *
                                                                                             np.amax(self.Q_B[player_a.current_position, player_b.current_position, player_with_ball_next_step]))

                # calculate error for p
                # Calculate error for plot
                if state == (0, 2) and state_b == (0, 1) and action == 1 and player_with_ball and action_b == 4:
                    state_count += 1
                    error = abs(self.Q[(state, state_b, player_with_ball)][action][action_b] - previous_value)
                    self.errors.append(error)
                else:
                    error = None
                    self.errors.append(None)

                state = player_a.current_position
                state_b = player_b.current_position
                player_with_ball = player_with_ball_next_step

                self.alpha = self.alpha * self.alpha_decay if self.alpha > self.alpha_min else self.alpha_min
                self.epsilon = self.epsilon * self.epsilon_decay if self.epsilon > self.epsilon_min else self.epsilon_min

                if number_of_steps % 10000 == 0:
                    print("Iteration: ", n, number_of_steps, error, previous_value, player_a.rewards, self.alpha, self.epsilon, self.Q[state_for_plot][1][4], previous_value, state_count)

                if terminated:
                    break


        with open('friendQ.txt', 'w') as f:
            f.write(json.dumps(self.errors))
        return self.errors






q_agent = FriendQLearningAgent()
err = q_agent.solve()
plot_res(err, 'Friend-Q')