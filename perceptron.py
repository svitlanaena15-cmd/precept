#реалізація елементарного перцептрона з а та а навчанням

import random

#ініціалізація ваг S->A фіксовані і A->R навчальні
def init_weights(n_input, n_hidden, n_output):
    #фіксовані ваги S->A: можна задати фіксовані ознаки (0 або 1)
    #шаблони приклади
    S_A = []
    # детектори
    features = [
    #S
    [1,2,3, 10,11,12, 22,23,24],      # вигини S
    [0,5,10, 14,19,24],              # контур

    #V
    [0,6,12,18,24],                  # діагоналі V
    [4,8,12,16,20],

    #Y
    [0,6,12, 17,22],                 # верхні гілки
    [12,17,22],                      # ніжка Y

    #E
    [0,1,2,3,4, 10,11,12,13,14],     # верх + середина
    [20,21,22,23,24]                # низ
]

    for i in range(n_hidden):
        w = [0]*n_input
        for idx in features[i]:
            w[idx] = 1
        S_A.append(w)
 #Ннавчальні ваги A->R
    A_R = [[random.uniform(-1,1) for j in range(n_output)] for i in range(n_hidden)]
    return S_A, A_R

def forward(x, S_A, A_R):
    hidden = []
    for i, weights in enumerate(S_A):
        s = sum(w * xi for w, xi in zip(weights, x))
        #поріг для простоти взятий 1
        hidden.append(1 if s >= 3 else 0)
    outputs = []
    for j in range(len(A_R[0])):
        s = sum(A_R[i][j] * hidden[i] for i in range(len(hidden)))
        outputs.append(1 if s >= 0 else -1)
    return hidden, outputs

#НАВЧАННЯ α-перцептрона:
def train_alpha(S_A, A_R, data, labels, eta, max_epochs=1000):
    #data: список векторів-вхідних сигналів /// labels: список цільових векторів виходів (+1/-1 для кожної букви)
    n_hidden = len(S_A)
    n_output = len(A_R[0])
    for epoch in range(max_epochs):
        errors = 0
        for x, target in zip(data, labels):
            hidden, outputs = forward(x, S_A, A_R)
            for j in range(n_output):
                if outputs[j] != target[j]:
                    errors += 1 
                    for i in range(n_hidden): 
                        if hidden[i] == 1:
                            A_R[i][j] += eta * target[j] #Коригування ваг
        if errors == 0:
            break
    return epoch+1  # кількість пройдених епох

#НАВЧАННЯ γ-перцептрона:
def train_gamma(S_A, A_R, data, labels, eta, max_epochs=1000):
    n_hidden = len(S_A)
    n_output = len(A_R[0])
    for epoch in range(max_epochs):
        errors = 0
        for x, target in zip(data, labels):
            hidden, outputs = forward(x, S_A, A_R)
            for j in range(n_output):
                if outputs[j] != target[j]:
                    errors += 1
                    N_active = sum(hidden)
                    change_sum = eta * target[j] * N_active
                    for i in range(n_hidden):
                        delta = eta * target[j] if hidden[i] == 1 else 0
                        delta -= (change_sum / float(n_hidden))
                        A_R[i][j] += delta
        if errors == 0:
            break
    return epoch+1
