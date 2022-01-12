from datetime import time

import numpy as np
import matplotlib.pyplot as plt

def plot_res(errors, title):
    x_axis = np.arange(len(errors))
    values = np.array(errors).astype(np.double)
    null_mask = np.isfinite(values)
    plt.xlim([0, len(errors)])
    plt.ylim([0, 0.5])
    plt.plot(x_axis[null_mask], values[null_mask], linestyle='-', color="black", linewidth=0.5)
    plt.xlabel('Simulation iteration ')
    plt.ylabel('Q-Value Difference')
    plt.title(title)
    
    plt.show()



# train_acc_last_epoch = [0.04745154107114619, 0.04677034069126021, 0.0486915734102455, 0.04659852663785885, 0.04707324619470105]
# valid_acc_last_epoch = [0.9888958333333333, 0.98875, 0.9885208333333333, 0.9892291666666667, 0.9890416666666667]
# test_acc_avg = [0.9756, 0.9761, 0.9742, 0.9765, 0.9765]

# train_acc_last_epoch = [0.9887916666666666, 0.9883333333333333, 0.98825, 0.9892708333333333, 0.9888333333333333]
# valid_acc_last_epoch = [0.9768333333333333, 0.975, 0.9728333333333333, 0.976, 0.9755]
# test_acc_avg =[0.9758, 0.9735, 0.9742, 0.9745, 0.9761]

train_acc_last_epoch = [0.9967916666666666, 0.9971458333333333, 0.9969583333333333, 0.9970208333333334, 0.996875]
valid_acc_last_epoch =[0.9755833333333334, 0.9755833333333334, 0.9764166666666667, 0.9755833333333334, 0.9759166666666667]
test_acc_avg =[0.9769, 0.9768, 0.9772, 0.9778, 0.9782]


fig = plt.figure()
plt.plot(np.arange(len(train_acc_last_epoch)), train_acc_last_epoch, label="Training Accuracy Last Epoch")
plt.plot(np.arange(len(valid_acc_last_epoch)), valid_acc_last_epoch, label="Validation Accuracy Last Epoch")
plt.plot(np.arange(len(test_acc_avg)), test_acc_avg, label="Test Accuracy")

plt.title('Accuracy over 5 iterations')
plt.xlabel('Epochs ')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('Accuracy Avg.png')

print(np.mean(train_acc_last_epoch), np.mean(valid_acc_last_epoch), np.mean(test_acc_avg) )