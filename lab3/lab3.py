import numpy as np
import matplotlib.pyplot as plt

# data = np.loadtxt('Iris.csv', delimiter = ',')
# X = data[:,0:-1]
# Y = data[:,-1]
# # разбиение на выборки случайным образом
# indices = np.arange(len(X))
# np.random.shuffle(indices)
# train=indices[0:100]
# test=indices[100:]
# X_train = X[train]
# Y_train = Y[train]
# X_test = X[test]
# Y_test = Y[test]
# # вычисления по формуле
# Yn = np.zeros((len(Y_train), 3))
# for i in range(len(Y_train)):
#     j1 = int(Y_train[i])
#     Yn[i, j1] = 1
# C = np.dot(X_train.T,X_train)
# B = np.dot(Yn.T, X_train)
# C = np.linalg.inv(C)
# A = np.dot(B,C)
# Ypred = np.zeros(len(Y_test), dtype=np.uint32)
# for i in range(len(X_test)):
#     Ypred[i] = np.argmax(np.dot(A,X_test[i]), axis = 0)
#
# print('Доля правильных ответов: ', 100*(1-np.sum(np.abs(Y_test - Ypred))/len(Y_test)))
#
#
# d = np.loadtxt('data-test.csv', delimiter = ',')
# data = d[:10]
# test = d[10:, 0:2]
# X = data[:,0:2]
# Y = data[:,2]
# X0 = X[Y==1]
# X1 = X[Y==2]
# X2 = X[Y==3]
# C = np.zeros(len(test))
# for i in range(len(test)):
#     inear = 0
#     print(i)
#     d2near = np.dot(X[0] - test[i],X[0]-test[i])
#     for j in range(1,len(X)):
#         d2 = np.dot(X[j]-test[i],X[j]-test[i])
#         if d2 < d2near:
#             d2near = d2
#             inear = j
#     C[i] = Y[inear]
# for i in range(len(C)):
#     print('Для пары ', test[i], ' класс: ', C[i])
# plt.plot(X0[:, 0], X0[:, 1],'s', ms=9)
# plt.plot(X1[:, 0], X1[:, 1],'o', ms=9)
# plt.plot(X2[:, 0], X2[:, 1],'^', ms=9)
# plt.plot(test[:, 0], test[:, 1],'*', ms=15)
# plt.show()

# задания 1 1)
data = np.loadtxt('otdih-train.csv', delimiter = ',')
new = np.loadtxt('otdih-idk.csv', delimiter = ',')
X_train = data[:,:-1]
Y_train = data[:,-1]
X_test = new[:,0:2]
print(X_train)
print(Y_train)
print(X_test)
# вычисления по формуле
Yn = np.zeros((len(Y_train), 3))
for i in range(len(Y_train)):
    j1 = int(Y_train[i])
    Yn[i, j1] = 1
C = np.dot(X_train.T,X_train)
B = np.dot(Yn.T, X_train)
C = np.linalg.inv(C)
A = np.dot(B,C)
Ypred = np.zeros(len(X_test), dtype=np.uint32)
for i in range(len(X_test)):
    Ypred[i] = np.argmax(np.dot(A,X_test[i]), axis = 0)

for i in range(len(X_test)):
    print('Клиент', i+10+1, X_test[i], ' класс:', Ypred[i])

# print("Классы:")
# for i in range(len(Y_test)):
#     print(i+1+10, Ypred[i])
# print('Доля правильных ответов: ', 100*(1-np.sum(np.abs(Y_test - Ypred))/len(Y_test)))

# 1 2)

K = 5

def knn(X, Y, x0, k):
    d2 = np.zeros(len(X))
    for j in range(len(X)):
        d2[j] = np.dot(X[j] - x0, X[j] - x0)
    near = np.argsort(d2, kind='stable')[:k]      # индексы k ближайших соседей
    classes, counts = np.unique(Y[near], return_counts=True)
    best = classes[counts == counts.max()]
    if len(best) == 1:
        return best[0], near
    for j in near:
        if Y[j] in best:
            return Y[j], near

    # C = np.zeros(len(test))
    # for i in range(len(test)):
    #     inear = 0
    #     d2near = np.dot(X[0] - test[i], X[0] - test[i])
    #     for j in range(1, len(X)):
    #         d2 = np.dot(X[j] - test[i], X[j] - test[i])
    #         if d2 < d2near:
    #             d2near = d2
    #             inear = j
    #     C[i] = Y[inear]
    return C

data = np.loadtxt('otdih-train.csv', delimiter = ',')
new = np.loadtxt('otdih-idk.csv', delimiter = ',')
test = new[:,0:2]
X = data[:,:-1]
Y = data[:,-1]
X0 = X[Y==0]
X1 = X[Y==1]
Cl = np.zeros(len(test))
for i in range(len(test)):
    Cl[i], near = knn(X, Y, test[i], K)
    print(f'Клиент {i}: {test[i]}; соседи: {data[near, 0].astype(int)}\nКлассы соседей: {Y_train[near].astype(int)}; '
          f'Класс: {int(Cl[i])}')

# 2
print('Iris')
data = np.loadtxt('Iris.csv', delimiter = ',')
X = data[:,0:-1]
Y = data[:,-1]
indices = np.arange(len(X))
np.random.shuffle(indices)
train = indices[0:100]
test = indices[100:]

X_train_i = X[train]
Y_train_i = Y[train]
X_test_i = X[test]
Y_test_i = Y[test]

C = np.zeros(len(test))
for i in range(len(test)):
    C[i], near = knn(X, Y, test[i], K)
    print('Для пары ', test[i], ' класс: ', C[i])
n = len(X)
N = len(X_train_i)
err = np.sum(C != Y_test_i) / (n - N)
print('ошибка:', err)
print('Доля правильных ответов:', 100 * (1 - err))