import copy
import random

start_goal_states =[[[(0,1),(0,2)], [[(0, 3), (1, 3)] , [(0, 0), (1, 0)]]],
                                [[(1,1),(1,2)], [[(0, 3), (1, 3)] , [(0, 0), (1, 0)]]],
                                [[(0,2),(0,1)], [[(0, 0), (1, 0)] , [(0, 3), (1, 3)]] ],
                                [[(1,2),(1,1)], [[(0, 0), (1, 0)], [(0, 3), (1, 3)] ]]
                                ]

class Player(object):
    def __init__(self):
        self.current_position = None
        self.goal_states = None
        self.rewards = 0
        self.previous_states = []
        self.ball_in_possession = False

    def get_position(self):
        return self.current_position

    def set_position(self, position):
        self.current_position = position

class SoccerEnv(object):
    def __init__(self, start_states = start_goal_states):
        self.actions = ['N', 'S', 'E', 'W', 'Stick']
        self.action_space = len(self.actions)
        self.action_index = [0, 1, 2, 3, 4]
        self.action_coordinate_map = [[-1, 0 ], [ 1, 0 ], [ 0, 1 ], [ 0, -1 ], [ 0, 0 ]]
        self.transition_table = {}
        # Players starting opposite each other in middle 2 columns
        self.start_goal_states = start_states

        # self.start_goal_states = [ [[(0,2),(0,1)], [[(0, 0), (1, 0)] , [(0, 3), (1, 3)]] ]]
        # Random start and goal states
        # self.A_start_states = [(0,2), (0,3), (1,2), (1, 3)]
        # self.B_start_states = [(0, 0), (1, 0), (0, 1), (1, 1)]
        # self.A_start_states = [(0,2), (1,2)]
        # self.B_start_states = [ (0, 1), (1, 1)]
        # self.start_goal_states = [
        #                           [[random.choice(self.A_start_states), random.choice(self.B_start_states)], [[(0, 0), (1, 0)], [(0, 3), (1, 3)]]]
        #                           ]
        # self.start_goal_states = [[[(0, 3), (0, 0)], [[(0, 0), (1, 0)], [(0, 3), (1, 3)]]]]
        # self.start_goal_states = [[[(0, 2), (0, 1)], [[(0, 0), (1, 0)], [(0, 3), (1, 3)]]]]
        self.number_of_players = 2
        self.player_map = {0: 'A', 1: 'B'}
        self.x_max = 1
        self.y_max = 3

        self.players = []

        self.player_a = Player()
        self.player_b = Player()
        self.players.append(self.player_a)
        self.players.append(self.player_b)
        self.terminated = False
        self.states = [['.', '.','.', '.'],
                       ['.', '.','.', '.']]

        self.player_with_ball = None

    def set_start_goal_states(self):
        initial_states, goal_states = self.start_goal_states[random.randrange(len(self.start_goal_states))]
        self.player_a.current_position = initial_states[0]
        self.player_b.current_position = initial_states[1]

        self.player_a.goal_states = copy.deepcopy(goal_states[0])
        self.player_b.goal_states = copy.deepcopy(goal_states[1])

        # print("States defined: Player A", self.player_a.current_position, self.player_a.goal_states)
        # print("States defined: Player B", self.player_b.current_position, self.player_b.goal_states)

        return initial_states, goal_states

    def do_ball_toss(self):

        if len(self.start_goal_states) > 1:
            player_chosen = random.randrange(self.number_of_players)
            # print("Player", self.player_map[player_chosen], "won the toss")
            if player_chosen:
                self.player_b.ball_in_possession = True
            else:
                self.player_a.ball_in_possession = True
        else:
            player_chosen = 1
            self.player_b.ball_in_possession = True

        self.player_with_ball = player_chosen

        return player_chosen

    def get_next_position(self, current_position, action):
        next_position = ( current_position[0] + self.action_coordinate_map[action][0],
                          current_position[1] + self.action_coordinate_map[action][1])

        if 0 <= next_position[0] <= self.x_max and 0 <= next_position[1] <= self.y_max :
            return next_position
        else:
            return current_position

    def step(self, player_a_action, player_b_action):
        # Get hypothetical positions
        player_a_position = self.get_next_position(self.player_a.current_position, player_a_action)
        player_b_position = self.get_next_position(self.player_b.current_position, player_b_action)
        # print("hypothetical positions ", player_a_position, player_b_position)
        # Randomly choose which players action to execute
        lucky_player = random.randrange(self.number_of_players)

        # print("Player ", self.player_map[lucky_player] ,"action")
        self.execute_players_actions(lucky_player, player_b_position, player_a_position)
        # self.render()
        if self.terminated:
            if self.player_a.ball_in_possession:
                player_with_ball = 0
            else:
                player_with_ball = 1
            return self.player_a, self.player_b, self.terminated, player_with_ball

        # print("Player ", self.player_map[not lucky_player], "action")
        self.execute_players_actions(not lucky_player, player_b_position, player_a_position)
        # self.render()

        if self.player_a.ball_in_possession:
            player_with_ball = 0
        else:
            player_with_ball = 1

        return self.player_a, self.player_b, self.terminated, player_with_ball

    def get_set_game_states(self, player_a_action, player_b_action, player_a_current_position, player_b_current_position,
                   lucky_player):
        key = (player_a_action, player_b_action, player_a_current_position, player_b_current_position, lucky_player)

        if key in self.transition_table.keys():
            # print("getting from transition table")
            self.player_a.current_position, self.player_b.current_position, self.terminated, player_with_ball, self.player_a.rewards \
                , self.player_b.rewards, self.player_a.ball_in_possession, self.player_b.ball_in_possession = self.transition_table[key]

        else:
            self.player_a.current_position, self.player_b.current_position, self.terminated, player_with_ball, self.player_a.rewards \
                , self.player_b.rewards, self.player_a.ball_in_possession, self.player_b.ball_in_possession = self.step_cache(player_a_action, player_b_action, player_a_current_position, player_b_current_position,
                   lucky_player)
            self.transition_table[key] = (self.player_a.current_position, self.player_b.current_position, self.terminated, player_with_ball, self.player_a.rewards \
                , self.player_b.rewards, self.player_a.ball_in_possession, self.player_b.ball_in_possession)

        return self.player_a, self.player_b, self.terminated, player_with_ball

    def step_cache(self, player_a_action, player_b_action, player_a_current_position, player_b_current_position,
                   lucky_player):
        # Get hypothetical positions
        player_a_position = self.get_next_position(player_a_current_position, player_a_action)
        player_b_position = self.get_next_position(player_b_current_position, player_b_action)
        # print("hypothetical positions ", player_a_position, player_b_position)

        # Randomly choose which players action to execute
        # print("Player ", self.player_map[lucky_player] ,"action")
        self.execute_players_actions(lucky_player, player_b_position, player_a_position)
        # self.render()
        if self.terminated:
            if self.player_a.ball_in_possession:
                player_with_ball = 0
            else:
                player_with_ball = 1
            return self.player_a.current_position, self.player_b.current_position, self.terminated, player_with_ball, self.player_a.rewards, self.player_b.rewards, self.player_a.ball_in_possession, self.player_b.ball_in_possession

        # print("Player ", self.player_map[not lucky_player], "action")
        self.execute_players_actions(not lucky_player, player_b_position, player_a_position)
        # self.render()

        if self.player_a.ball_in_possession:
            player_with_ball = 0
        else:
            player_with_ball = 1

        return self.player_a.current_position, self.player_b.current_position, self.terminated, player_with_ball, self.player_a.rewards, self.player_b.rewards, \
               self.player_a.ball_in_possession, self.player_b.ball_in_possession


    def execute_players_actions(self, player, player_b_position, player_a_position):
        if player: # b
            # Player A gets the ball
            if player_b_position == self.player_a.current_position and self.player_b.ball_in_possession:
                self.player_b.ball_in_possession = False
                self.player_a.ball_in_possession = True
                self.player_b.rewards = 0
                self.terminated = False
                # self.player_b.current_position = self.player_b.current_position Does not change
                # print("Player B lost the ball")
            else:
                if player_b_position in self.player_b.goal_states and self.player_b.ball_in_possession and player_b_position != self.player_a.current_position:
                    self.player_a.rewards = -100
                    self.player_b.rewards = 100
                    self.terminated = True
                    self.player_b.current_position = player_b_position
                    if player_a_position != self.player_b.current_position: # After B moved if A can move then set A's position and terminate
                        self.player_a.current_position = player_a_position
                    # Game over
                    return self.player_a, self.player_b, self.terminated
                elif player_b_position in self.player_a.goal_states and self.player_b.ball_in_possession and player_b_position!= self.player_a.current_position:
                    self.player_a.rewards = 100
                    self.player_b.rewards = -100
                    self.terminated = True
                    self.player_b.current_position = player_b_position
                    if player_a_position != self.player_b.current_position:
                        self.player_a.current_position = player_a_position
                    # Game over
                    return self.player_a, self.player_b, self.terminated
                else:
                    if player_b_position != self.player_a.current_position:
                        self.player_b.rewards = 0
                        self.player_b.current_position = player_b_position
                        self.terminated = False


        else:
            if player_a_position == self.player_b.current_position and self.player_a.ball_in_possession:
                self.player_a.ball_in_possession = False
                self.player_b.ball_in_possession = True
                self.terminated = False
                self.player_a.rewards = 0
                # self.player_a.current_position = self.player_a.current_position  # does not change
                # print("Player A lost the ball")
            else:
                if player_a_position in self.player_a.goal_states and self.player_a.ball_in_possession and player_a_position != self.player_b.current_position:
                    self.player_a.rewards = 100
                    self.player_b.rewards = -100
                    self.terminated = True
                    self.player_a.current_position = player_a_position
                    if player_b_position != self.player_a.current_position:
                        self.player_b.current_position = player_b_position
                    # Game over
                    return self.player_a, self.player_b, self.terminated
                elif player_a_position in self.player_b.goal_states and self.player_a.ball_in_possession and player_a_position != self.player_b.current_position:
                    self.player_a.rewards = -100
                    self.player_b.rewards = 100
                    self.terminated = True
                    self.player_a.current_position = player_a_position

                    if player_b_position != self.player_a.current_position:
                        self.player_b.current_position = player_b_position
                    # Game over
                    return self.player_a, self.player_b, self.terminated
                else:
                    if  player_a_position != self.player_b.current_position:
                        self.player_a.rewards = 0
                        self.player_a.current_position = player_a_position
                        # self.player_a.current_position = player_a_position
                        self.terminated = False

    def reset(self):
        self.actions = ['N', 'S', 'E', 'W', 'Stick']
        self.action_space = len(self.actions)
        self.action_index = [0, 1, 2, 3, 4]
        self.action_coordinate_map = [[-1, 0], [1, 0], [0, 1], [0, -1], [0, 0]]
        self.start_goal_states = self.start_goal_states
        self.number_of_players = 2
        self.player_map = {0: 'A', 1: 'B'}
        self.x_max = 1
        self.y_max = 3

        self.players = []

        self.player_a = Player()
        self.player_b = Player()
        self.players.append(self.player_a)
        self.players.append(self.player_b)
        self.terminated = False
        self.states = [['.', '.', '.', '.'],
                       ['.', '.', '.', '.']]

        self.player_with_ball = None

        self.set_start_goal_states()
        self.do_ball_toss()
        return self.player_a.current_position, self.player_b.current_position, self.player_with_ball


    def render(self):
        copied_states = copy.deepcopy(self.states)

        copied_states[self.player_a.current_position[0]][self.player_a.current_position[1]] = 'A'
        copied_states[self.player_b.current_position[0]][self.player_b.current_position[1]] = 'B'
        print(copied_states[0])
        print(copied_states[1])


# To test soccer environment
# test_env = SoccerEnv()
# test_env.reset()
# test_env.render()
# while True:
#     p1, p2, terminated, player_with_ball = test_env.step(random.randrange(5), random.randrange(5))
#     print("-----------")
#     test_env.render()
#     if terminated:
#         print("Game ended ", p1.rewards, p2.rewards)
#         break

