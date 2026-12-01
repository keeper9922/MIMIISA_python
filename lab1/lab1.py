import numpy as np
import matplotlib.pyplot as plt
# zad1:
data = np.loadtxt('data-hubble.csv', delimiter =' ')
X = data[:,1]
Y = data[:,0]
# print(X)
# print(len(X))
# print(Y)
# print(len(Y))
A = np.array([
    [len(X), np.sum(X)],
    [np.sum(X), np.dot(X,X)]
]
)
b = np.array([np.sum(Y), np.dot(X,Y)])
a = np.linalg.inv(A).dot(b)
print(a)
plt.plot(X,Y,'ro')
Xl = np.array([X[0], X[-1]])
Yl = np.array([a[0]+a[1]*Xl[0], a[0]+a[1]*Xl[1]])
plt.plot(Xl,Yl)
plt.show()
# zad2:
data = np.loadtxt('data-sovetskiy.csv', delimiter =' ')
X = data[:,1:3]
Y = data[:,0]
XX = np.copy(data)
XX[:,0] = 1
A = np.dot(XX.T, XX) #вычисление X^T*X
b = np.dot(XX.T, Y) #вычисление X^T*y
a = np.linalg.inv(A).dot(b) #вычисление (X^T*X)^-1*X^T*y (формула 3)
print(a)
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:,0], X[:,1], Y, s=12)
x = np.linspace(min(X[:,0]), max(X[:,0]),10)
y = np.linspace(min(X[:,1]), max(X[:,1]),10)
xgrid, ygrid = np.meshgrid(x, y)
zgrid = a[0] + a[1]*xgrid + a[2]*ygrid
ax.plot_surface(xgrid, ygrid, zgrid, color='red')
plt.show()
