from letters import get_input_vector
from perceptron import forward, init_weights, train_alpha, train_gamma

# дані
letters = ['S', 'V', 'Y', 'E']
data = [get_input_vector(L) for L in letters]
#цілі: один з 4х виходів повинен бути +1, інші -1
labels = []
for i in range(4):
    vec = [-1, -1, -1, -1]
    vec[i] = 1
    labels.append(vec)

#Ініціалізація ваги
n_input = len(data[0])
n_hidden = 8
n_output = 4
S_A, A_R_init = init_weights(n_input, n_hidden, n_output)

# Навчання а-перцептрона (альфа)
import copy
A_R_alpha = copy.deepcopy(A_R_init)
epochs_alpha = train_alpha(S_A, A_R_alpha, data, labels, eta=0.3)
print(f"α-перцептрон навчився за {epochs_alpha} епох")

# Навчання γ-перцептрона (гамма)
A_R_gamma = copy.deepcopy(A_R_init)
epochs_gamma = train_gamma(S_A, A_R_gamma, data, labels, eta=0.3)
print(f"γ-перцептрон навчився за {epochs_gamma} епох")

# Перевірка правильності класифікації
print("\nРезультати класифікації:")
for L, x in zip(letters, data):
    _, out_alpha = forward(x, S_A, A_R_alpha)
    _, out_gamma = forward(x, S_A, A_R_gamma)
    print(f"Буква {L}: α -> {out_alpha}, γ -> {out_gamma}")
