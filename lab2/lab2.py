import numpy as np
import matplotlib.pyplot as plt

MONTH = 0 # 0..11
# replace 999.9
def read_data(filename):
    data = np.loadtxt(filename, delimiter=',')
    orig = data.copy()
    for j in range(1, data.shape[1]):
        for i in range(len(data)):
            if orig[i,j] == 999.9:
                neighbours = []
                for k in range(i-1, -1, -1):
                    if orig[k,j] != 999.9:
                        neighbours.append(orig[k,j])
                        break
                for k in range(i+1, len(data)):
                    if orig[k,j] != 999.9:
                        neighbours.append(orig[k,j])
                        break
                data[i,j] = round(np.mean(neighbours), 1)
    return data


def MSE(y,y_):
    return (1/len(y))*np.sum((y-y_)**2)


def MAE(y,y_):
    return (1/len(y))*np.sum(abs(y-y_))


X = np.array([_ for _ in range(1938, 2026+1)])
Y = []
data = read_data("data_t.csv")
for i in data:
    Y.append(list(map(float, i.split(","))))
Y = np.array(Y).T
# print(Y)
half_indices = round(0.75*len(X))
# print(len(X))
# print(half_indices)
indices = np.arange(len(X))
np.random.shuffle(indices)
train=indices[0:half_indices]
test=indices[half_indices:]
X_train = X[train]
Y_train = Y[MONTH][train]
X_test = X[test]
Y_test = Y[MONTH][test]

print("Train:", len(X_train), len(Y_train))
print("Test:", len(X_test), len(Y_test))
plt.scatter(X_train, Y_train, marker='x', color='red')
plt.scatter(X_test, Y_test, marker='o', color='green')
plt.grid(True)

#Линейная регрессия
A = np.array(
    [
        [len(X_train), np.sum(X_train)],
        [np.sum(X_train), np.dot(X_train,X_train)]
     ]
)
b = np.array([np.sum(Y_train), np.dot(X_train,Y_train)])
a = np.linalg.inv(A).dot(b)

Xl = np.linspace(min(X_train), max(X_train),10)
Yl = a[0]+a[1]*Xl
# считаем MSE и MAE для тестовой выборки
Y_ = a[0]+a[1]*X_test
print("Линейная:", MSE(Y_test, Y_), MAE(Y_test, Y_))

plt.plot(Xl,Yl,label="y = ax + b", color=(0, 0, 1))

# квадратичная

A = np.array([[np.sum(X_train**4), np.sum(X_train**3), np.sum(X_train**2)],
[np.sum(X_train**3), np.sum(X_train**2), np.sum(X_train)],
[np.sum(X_train**2), np.sum(X_train),len(X_train) ]])
b = np.array([np.sum(X_train**2*Y_train), np.sum(X_train*Y_train), np.sum(Y_train)])
a = np.linalg.inv(A).dot(b)

Xl = np.linspace(min(X_test), max(X_test),10)
Yl = a[0]*Xl**2+a[1]*Xl + a[2]
plt.plot(Xl,Yl, label="y = ax2 + bx + c", color=(0.3, 0.1, 0.8, 0.6))

# считаем MSE и MAE для тестовой выборки
Y_ = a[0]*X_test**2+a[1]*X_test + a[2]
print("Квадратичная:", MSE(Y_test, Y_), MAE(Y_test, Y_))

# эксп
X_train=X_train/10 # уменьшаем значения X для корректной работой с экспонентой
X_test=X_test/10
A = np.array([[np.sum(np.exp(2*X_train)), len(X_train), np.sum(np.exp(X_train))],
[len(X_train), np.sum(np.exp(-2*X_train)), np.sum(np.exp(-1*X_train))],
[np.sum(np.exp(X_train)), np.sum(np.exp(-1*X_train)),len(X_train) ]])
b = np.array([np.sum(np.exp(X_train)*Y_train), np.sum(np.exp(-1*X_train)*Y_train), np.sum(Y_train)])
a = np.linalg.inv(A).dot(b)
print(a)
X_train=X_train*10
X_test=X_test*10
Xl = np.linspace(min(X_test), max(X_test),10)
Yl = a[0]*np.exp(Xl/10)+a[1]*np.exp(-1*Xl/10) + a[2]
plt.plot(Xl,Yl, label="y = aex + be−x + c", color=(0.5, 0.2, 1, 0.3))
#считаем MSE и MAE для тестовой выборки
Y_ = a[0]*np.exp(X_test/10)+a[1]*np.exp(-1*X_test/10) + a[2]
print("С эксп.:", MSE(Y_test, Y_), MAE(Y_test, Y_))

plt.xlabel('год')
plt.ylabel('темп.')
plt.legend()

plt.show()
