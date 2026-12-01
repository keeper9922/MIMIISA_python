import numpy as np

# разбиение диапазона на k равных промежутков, значение -> номер промежутка
def razbit(X, mn, mx, k):
    Xr = np.floor((X - mn) / (mx - mn) * k).astype(int)
    return np.clip(Xr, 0, k - 1)


def bayes(X, Y, Xo, n_cls, k):
    n = len(X)
    m = len(X[0])
    N = np.zeros(n_cls)
    Z = []
    for i in range(m):
        Z.append(list(range(k)))
    for j in range(n_cls):
        N[j] = np.count_nonzero(Y==j)
    M = []
    for i in range(m):
        rw = []
        for j in range(n_cls):
            cl = []
            for s in range(len(Z[i])):
                Xi = X[:,i]
                Xijs = Xi[np.where((Xi==Z[i][s]) & (Y==j))]
                cl.append(len(Xijs))
            rw.append(cl)
        M.append(rw)
    PP = np.zeros(n_cls)
    for j in range(n_cls):
        P = 1
        for i in range(m):
            P = P*M[i][j][Z[i].index(Xo[i])]/N[j]
        PP[j] = P*N[j]/n
    if np.sum(PP) == 0:
        return PP, -1
    PP = PP/np.sum(PP)
    return PP, np.argmax(PP)


# 1
K = 2
data = np.loadtxt('../lab3/otdih-train.csv', delimiter = ',')
new = np.loadtxt('../lab3/otdih-idk.csv', delimiter = ',')
X = data[:,:-1]
Y = data[:,-1]
mn = X.min(axis=0)
mx = X.max(axis=0)
Xr = razbit(X, mn, mx, K)
Xnew = razbit(new, mn, mx, K)
for i in range(len(new)):
    PP, res = bayes(Xr, Y, Xnew[i], 2, K)
    print('Клиент', i+10+1, new[i], Xnew[i], 'вероятности:', PP, ' класс:', res)

# 2
print('Iris')
K = 4
data = np.loadtxt('../lab3/Iris.csv', delimiter = ',')
X = data[:,0:-1]
Y = data[:,-1]
np.random.seed(1)
indices = np.arange(len(X))
np.random.shuffle(indices)
train = indices[0:100]
test = indices[100:]
X_train = X[train]
Y_train = Y[train]
X_test = X[test]
Y_test = Y[test]

mn = X_train.min(axis=0)
mx = X_train.max(axis=0)
Xr_train = razbit(X_train, mn, mx, K)
Xr_test = razbit(X_test, mn, mx, K)
C = np.zeros(len(X_test))
for i in range(len(X_test)):
    PP, C[i] = bayes(Xr_train, Y_train, Xr_test[i], 3, K)
    print('Для ', X_test[i], ' класс: ', C[i], ' верный: ', Y_test[i])
n = len(X)
N = len(X_train)
err = np.sum(C != Y_test) / (n - N)
print('Ошибка:', err)
print('Доля правильных ответов:', 100 * (1 - err))
