import numpy as np
import matplotlib.pyplot as plt

# primer 1:
# data = np.loadtxt('data_vw.csv', delimiter = ' ')
# print(data.shape)
# X = data[:,0]
# Y = data[:,1]
# A = np.array([[np.sum(X*X*X*X), np.sum(X*X*X), np.sum(X*X)],
# [np.sum(X*X*X), np.sum(X*X), np.sum(X)],
# [np.sum(X*X), np.sum(X),len(X) ]])
# b = np.array([np.dot(X*X,Y), np.dot(X,Y), np.sum(Y)])
# a = np.linalg.inv(A).dot(b)
# print(a)
# plt.plot(X,Y,'ro')
# Xl = np.linspace(min(X), max(X),10)
# Yl = a[0]*Xl**2+a[1]*Xl + a[2]
# plt.plot(Xl,Yl)
# plt.show()
# primer 2:

def MSE(y,y_):
    return (1/len(y))*np.sum((y-y_)**2)


def MAE(y,y_):
    return (1/len(y))*np.sum(abs(y-y_))


X = np.array([_ for _ in range(1938, 2026+1)])
Y = []
with open("data_temp.csv", 'r') as csvfile:
    data = csvfile.readlines()
    for i in data:
        Y.append(list(map(float, i.split())))
    for _ in Y:
        print(_)
Y = np.array(Y).T
print(Y)
half_indices = round(0.75*len(X))
print(len(X))
print(half_indices)
indices = np.arange(len(X))
np.random.shuffle(indices)
train=indices[0:half_indices]
test=indices[half_indices:]
X_train = X[train]
Y_train = Y[0][train]
X_test = X[test]
Y_test = Y[0][test]

print("Train:", len(X_train), len(Y_train))
print("Test:", len(X_test), len(Y_test))

plt.scatter(X_train, Y_train, marker='x', color='red')
plt.scatter(X_test, Y_test, marker='o', color='green')
plt.show()
# # разбиение на выборки случайным образом
# indices = np.arange(len(X))
# np.random.shuffle(indices)
# train=indices[0:15]
# test=indices[15:]
# X_train = X[train]
# Y_train = Y[train]
# X_test = X[test]
# Y_test = Y[test]
# plt.scatter(X_train, Y_train, marker='x', color='red')
# plt.scatter(X_test, Y_test, marker='o', color='green')
# plt.show()
#
# #Линейная регрессия
# A = np.array([[len(X_train), np.sum(X_train)],
# [np.sum(X_train), np.dot(X_train,X_train)]])
# b = np.array([np.sum(Y_train), np.dot(X_train,Y_train)])
# a = np.linalg.inv(A).dot(b)
# print(a)
# Xl = np.linspace(min(X_train), max(X_train),10)
# Yl = a[0]+a[1]*Xl
# plt.scatter(X_train, Y_train, marker='x', color='red')
# plt.scatter(X_test, Y_test, marker='o', color='green')
# 20
# plt.plot(Xl,Yl)
# plt.show()
# #считаем MSE и MAE для тестовой выборки
# Y_ = a[0]+a[1]*X_test
# print(MSE(Y_test, Y_), MAE(Y_test, Y_))
#
# # квадратичная
# A = np.array([[np.sum(X_train**4), np.sum(X_train**3), np.sum(X_train**2)],
# [np.sum(X_train**3), np.sum(X_train**2), np.sum(X_train)],
# [np.sum(X_train**2), np.sum(X_train),len(X_train) ]])
# b = np.array([np.sum(X_train**2*Y_train), np.sum(X_train*Y_train), np.sum(Y_train)])
# a = np.linalg.inv(A).dot(b)
# print(a)
# plt.scatter(X_train, Y_train, marker='x', color='red')
# plt.scatter(X_test, Y_test, marker='o', color='green')
# Xl = np.linspace(min(X_test), max(X_test),10)
# Yl = a[0]*Xl**2+a[1]*Xl + a[2]
# plt.plot(Xl,Yl)
# plt.show()
# #считаем MSE и MAE для тестовой выборки
# Y_ = a[0]*X_test**2+a[1]*X_test + a[2]
# print(MSE(Y_test, Y_), MAE(Y_test, Y_))
#
# # дальше с эксп:
# X_train=X_train/10 #уменьшаем значения X для корректной работой с экспонентой
# X_test=X_test/10
# A = np.array([[np.sum(np.exp(2*X_train)), len(X_train), np.sum(np.exp(X_train))],
# [len(X_train), np.sum(np.exp(-2*X_train)), np.sum(np.exp(-1*X_train))],
# [np.sum(np.exp(X_train)), np.sum(np.exp(-1*X_train)),len(X_train) ]])
# b = np.array([np.sum(np.exp(X_train)*Y_train), np.sum(np.exp(-1*X_train)*Y_train), np.sum(Y_train)])
# a = np.linalg.inv(A).dot(b)
# print(a)
# X_train=X_train*10
# X_test=X_test*10
# plt.scatter(X_train, Y_train, marker='x', color='red')
# plt.scatter(X_test, Y_test, marker='o', color='green')
# Xl = np.linspace(min(X_test), max(X_test),10)
# Yl = a[0]*np.exp(Xl/10)+a[1]*np.exp(-1*Xl/10) + a[2]
# plt.plot(Xl,Yl)
# plt.show()
# #считаем MSE и MAE для тестовой выборки
# Y_ = a[0]*np.exp(X_test/10)+a[1]*np.exp(-1*X_test/10) + a[2]
# print(MSE(Y_test, Y_), MAE(Y_test, Y_))