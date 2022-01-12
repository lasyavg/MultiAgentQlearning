import json
import time
from collections import defaultdict

import numpy as np
from cvxopt import solvers
from cvxopt.modeling import op
from cvxopt.modeling import variable

from Project_3.graphUtils import plot_res
from Project_3.soccer_env import SoccerEnv

solvers.options['show_progress'] = False

class FoeQLearningAgent(object):
    def __init__(self, alpha = 0.1, alpha_decay = 0.9999942470415404):
        self.Q = None
        # self.alpha = 0.5
        # self.alpha_decay = 0.9999945

        self.alpha = alpha
        self.alpha_decay = alpha_decay
        self.alpha_min = 0.001

        self.gamma = 0.9
        self.start_states = [[[(0, 2), (0, 1)], [[(0, 0), (1, 0)], [(0, 3), (1, 3)]]]]
        self.env = SoccerEnv(self.start_states)

        self.errors = []


    def get_constraints(self, env, state, state_b, u, pi_var, player_with_ball):
        constraints = []
        for player_a_action in env.action_index:
            value = 0
            for player_b_action in env.action_index:
                value += float(self.Q[(state, state_b, player_with_ball)][player_b_action][player_a_action]) * pi_var[player_b_action]
            constraints.append((value >= u))

        return constraints

    def solve(self):
        """Create the Q table"""
        self.Q = defaultdict(lambda: np.ones((env.action_space, env.action_space)))
        env = self.env
        n = 0
        number_of_steps = 0
        max_number_of_steps = 10 ** 5
        state_for_plot = ((0, 2), (0, 1), 1)
        action_south = 1
        action_stick = 4
        state_count = 0
        error = 0
        abs_errors = []

        while number_of_steps < max_number_of_steps:
            n += 1
            state, state_b, player_with_ball = env.reset()
            while True:
                number_of_steps += 1
                previous_value = self.Q[state_for_plot][action_south][action_stick]
                # Choose action randomly
                action = np.random.randint(env.action_space)
                action_b = np.random.randint(env.action_space)

                # Apply actions randomly
                player_a, player_b, terminated, player_with_ball_next_step = env.step(action, action_b)

                # Create scalar optimization variables for all actions
                pi_var = [variable() for _ in env.action_index]
                utility = variable()
                constraints = [
                    pi_var[0] >= 0, pi_var[1] >= 0, pi_var[2] >= 0, pi_var[3] >= 0, pi_var[4] >= 0,
                    pi_var[0] + pi_var[1] + pi_var[2] + pi_var[3] + pi_var[4] == 1
                ]

                constraints.extend(self.get_constraints(env, player_a.current_position, player_b.current_position, utility, pi_var, player_with_ball_next_step))

                prob = op(-utility, constraints)
                prob.solve()
                max_value = utility.value[0]

                # update value of a state
                self.Q[(state, state_b, player_with_ball)][action][action_b] = (1 - self.alpha) * self.Q[(state, state_b, player_with_ball)][action][action_b] + \
                                                    self.alpha * (player_a.rewards + self.gamma * max_value )

                if state == (0, 2) and state_b == (0, 1) and action == 1 and player_with_ball and action_b == 4:
                    state_count += 1
                    error = abs(self.Q[state_for_plot][action_south][action_stick] - previous_value)
                    self.errors.append(error)
                    abs_errors.append(error)
                else:
                    error = None
                    self.errors.append(None)

                state = player_a.current_position
                state_b = player_b.current_position
                player_with_ball = player_with_ball_next_step

                self.alpha = self.alpha * self.alpha_decay if self.alpha > self.alpha_min else self.alpha_min

                if number_of_steps % 1000 == 0:
                    print("Iteration: ", n, number_of_steps, error, previous_value, player_a.rewards, self.alpha,
                          self.Q[state_for_plot][action_south][action_stick], previous_value, state_count, abs_errors[-10:])

                if terminated:
                    break


        with open('foeQ1.txt', 'w') as f:
            f.write(json.dumps(self.errors))
        return self.errors



q_agent = FoeQLearningAgent()
start_time = time.time()
err = q_agent.solve()
plot_res(err, 'Foe-Q')
print("--- %s seconds ---" % (time.time() - start_time))