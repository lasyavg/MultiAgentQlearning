import json
import random
import time
from collections import defaultdict

import numpy as np
from cvxopt import solvers
from cvxopt.modeling import op
from cvxopt.modeling import variable

from Project_3.graphUtils import plot_res
from Project_3.soccer_env import SoccerEnv

solvers.options['show_progress'] = False

class CeQLearningAgent(object):
    def __init__(self):
        self.Q = None
        self.alpha = 0.5
        self.alpha_decay = 0.9999945
        self.alpha_min = 0.001
        self.all_action_combinations = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
                                        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
                                        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),
                                        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
                                        (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]
        self.gamma = 0.9
        self.env = SoccerEnv()
        self.VA = defaultdict(lambda: 1)
        self.VB = defaultdict(lambda: 1)

        self.errors = []



    def get_constraint_equation(self, Q, action, state, pi_var):
        eqn = pi_var[(action, 0)] * float(Q[state][action][0]) + \
              pi_var[(action, 1)] * float(Q[state][action][1]) + \
              pi_var[(action, 2)] * float(Q[state][action][2]) + \
              pi_var[(action, 3)] * float(Q[state][action][3]) + \
              pi_var[(action, 4)] * float(Q[state][action][4])

        return eqn

    def get_constant_constraints(self, pi_var):
        constraints = []
        total_constraint = 0
        for each_combination in self.all_action_combinations:
            pi_var[each_combination] = variable()
            constraints.append(pi_var[each_combination] >= 0)
            total_constraint += pi_var[each_combination]

        constraints.append((total_constraint == 1))
        return constraints

    def get_constraints(self, env, Q, state_key, pi_var):
        constraints = []
        for action in env.action_index:
            lhs = self.get_constraint_equation(Q, action, state_key, pi_var)
            remaining_actions = list(set(env.action_index) - set({action}))
            for rem_action in remaining_actions:
                rhs = self.get_constraint_equation(Q, rem_action, state_key, pi_var)
                constraints.append((lhs >= rhs))

        return constraints


    def solve_lp(self, env, player_a, player_b, player_with_ball_next_step):
        # Create scalar optimization variables for all action combinations
        all_action_combinations = self.all_action_combinations
        state_key = (player_a.current_position, player_b.current_position, player_with_ball_next_step)

        pi_var = {}
        constraints = []
        # Create variables for lp
        constraints.extend(self.get_constant_constraints(pi_var))
        utility = variable()
        total_rewards = 0
        for each_combination in all_action_combinations:
            total_rewards += pi_var[each_combination] * (float(self.Q[state_key][each_combination[0]][each_combination[1]]) +
                                                         float(self.Q_B[state_key][each_combination[0]][each_combination[1]]))

        constraints.append((utility == total_rewards))
        constraints.extend(self.get_constraints(env, self.Q, state_key, pi_var ))
        constraints.extend(self.get_constraints(env, self.Q_B, state_key, pi_var))

        prob = op(-utility, constraints)
        prob.solve()

        if prob.status == 'optimal':
            self.VA[state_key] = sum([pi_var[each_combination].value[0] * self.Q[state_key][each_combination[0]][each_combination[1]] for each_combination in all_action_combinations])
            self.VB[state_key] = sum([pi_var[each_combination].value[0] * self.Q_B[state_key][each_combination[0]][each_combination[1]] for each_combination in all_action_combinations])

        return self.VA[state_key], self.VB[state_key]


    def solve(self):
        """Create the Q table"""
        self.Q = defaultdict(lambda: np.ones((env.action_space, env.action_space)))
        self.Q_B = defaultdict(lambda: np.ones((env.action_space, env.action_space)))
        env = self.env
        n = 0
        number_of_steps = 0
        max_number_of_steps = 10 ** 6
        state_for_plot = ((0, 2), (0, 1), 1)
        action_south = 1
        action_stick = 4
        state_count = 0
        abs_errors = []
        while number_of_steps < max_number_of_steps:
            n += 1
            state, state_b, player_with_ball = env.reset()
            while True:
                number_of_steps += 1
                previous_value = self.Q[state_for_plot][action_south][action_stick]
                current_state = (state, state_b, player_with_ball)
                # Choose action randomly
                action = np.random.randint(env.action_space)
                action_b = np.random.randint(env.action_space)

                # Apply actions randomly
                lucky_player = random.randrange(env.number_of_players)
                # Get hypothetical positions
                player_a, player_b, terminated, player_with_ball_next_step = env.get_set_game_states(action, action_b, state, state_b, lucky_player)
                max_value_a, max_value_b = self.solve_lp(env, player_a, player_b, player_with_ball_next_step)
                # update value of a state
                self.Q[current_state][action][action_b] = (1 - self.alpha) * self.Q[current_state][action][action_b] + \
                                                    self.alpha * (player_a.rewards + self.gamma * max_value_a )

                self.Q_B[current_state][action_b][action] = (1 - self.alpha) * self.Q_B[current_state][action_b][action] + \
                                                    self.alpha * (player_b.rewards + self.gamma * max_value_b )

                if state_for_plot == current_state and action == 1 and action_b == 4:
                    state_count += 1
                    error = abs(self.Q[current_state][action][action_b] - previous_value)
                    self.errors.append(error)
                    abs_errors.append(error)
                else:
                    self.errors.append(None)

                state = player_a.current_position
                state_b = player_b.current_position
                player_with_ball = player_with_ball_next_step

                self.alpha = self.alpha * self.alpha_decay if self.alpha > self.alpha_min else self.alpha_min

                if terminated:
                    break

                # if number_of_steps % 10000:
                #     print("Iteration: ", n, number_of_steps, error, previous_value, player_a.rewards, self.alpha,
                #           self.Q[state_for_plot][action_south][action_stick], previous_value, state_count, abs_errors[-10:])

        with open('ceQ1.txt', 'w') as f:
            f.write(json.dumps(self.errors))
            f.write('\n{},{}\n'.format(self.alpha, self.alpha_decay))


        return self.errors



q_agent = CeQLearningAgent()
start_time = time.time()
print(start_time)
err = q_agent.solve()
plot_res(err, 'Correlated-Q')
print("--- %s seconds ---" % (time.time() - start_time))