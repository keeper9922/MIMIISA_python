import numpy as np
import matplotlib.pyplot as plt
# zad1:
data = np.loadtxt('data_habbl.csv', delimiter = ' ')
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
ax.scatter(X[:,0], Y, s=12)
plt.show()
# zad2: