from Project_3.FriendQ import FriendQLearningAgent
from Project_3.Q_agent import QLearningAgent
from Project_3.graphUtils import plot_res


def get_alpha_decay(final_alpha, initial_alpha):
    alpha_decay = (final_alpha / initial_alpha) ** (1/700000)
    print(initial_alpha, alpha_decay)
    return initial_alpha, final_alpha, alpha_decay


alpha_values = []
alpha_values.append(get_alpha_decay(0.001, 0.1))
alpha_values.append(get_alpha_decay(0.001, 0.2))
alpha_values.append(get_alpha_decay(0.001, 0.3))
alpha_values.append(get_alpha_decay(0.001, 0.4))
alpha_values.append(get_alpha_decay(0.001, 0.5))
alpha_values.append(get_alpha_decay(0.001, 0.6))
alpha_values.append(get_alpha_decay(0.001, 0.7))
alpha_values.append(get_alpha_decay(0.001, 0.8))
alpha_values.append(get_alpha_decay(0.001, 0.9))
alpha_values.append(get_alpha_decay(0.001, 1))

print(alpha_values)

for alpha_vals in alpha_values:
    print("-------------------------------------------------")
    q_agent = QLearningAgent(alpha=alpha_vals[0], alpha_decay=alpha_vals[2])
    err = q_agent.solve()
    title = 'Q-learner '+ str(alpha_vals)
    plot_res(err, title )

for alpha_vals in alpha_values:
    print("-------------------------------------------------")
    q_agent = FriendQLearningAgent(alpha=alpha_vals[0], alpha_decay=alpha_vals[2])
    err = q_agent.solve()
    title = 'Friend-Q '+ str(alpha_vals)
    plot_res(err, title )