import matplotlib.pyplot as plt
import numpy as np
import math
import random
num = 100
text = "Some text"


print(num)
print(text)
print("Hello world!", num)


arr = [1,2,3,4,5] # определение массива
arr.append(6) # добавление нового элемента
print(arr) # вывод всего массива
print(arr[5]) # вывод элемнета массива

arr = [1,2,3,4,5]
for el in arr:
    print(el**3) # вывод третьих степеней чисел массива arr

X=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
Y=[0.01,0.04,0.09,0.16,0.25,0.36,0.49,0.64,0.81,1.0]
for x,y in zip(X,Y):
    print(x*x+y)

def f(x,y):
    return x+y
print(f(1,2)) # печатает 3

x=-12
if x<0 :
    y=-x
else:
    y=x
print(y) # вывод модуля числа x.

P=[]
f = open("coords.txt")
for line in f:
    x,y = line.split()
    P.append((float(x), float(y)))
f.close()
print(P)

N = 100
a = 0
b = 10
P = [] # массив всех точек
X = [] # массив координат x
Y = [] # массив координат y
for i in range(N):
    x = random.uniform(a,b)
    y = random.uniform(a,b)
    X.append(x)
    Y.append(y)
    P.append((x,y))

# массивы X и Y взяты из прошлого кода
plt.plot(X,Y,"ro")
plt.show()

# функция зависимости y от x
def f(x):
    return math.sin(x)
N = 100
a = 0
b = 10
P = []
X = []
Y = []
for i in range(N):
    x = a + i*(b-a)/N
    y = f(x)
    X.append(x)
    Y.append(y)
    P.append((x,y))
plt.plot(X,Y, "bx") # ’b’ - blue, x - вид точки на графике
plt.show()

A=[0,1]
B=[0,0]
def dist(A,B):#поиск расстояние между двумя точками
    dx=B[0]-A[0]
    dy=B[1]-A[1]
    return math.sqrt(dx**2+dy**2)
print(dist(A,B))

# 2
def dist(A,B):
    d=0
    for x,y in zip(A,B):
        d+=(x-y)*(x-y)
    return math.sqrt(d)

# pryamaya
e=[[0,0],[1,1]]
l=[[1,2],[3,1]]
def length(e): # вычисление длины отрезка
    return dist(e[0],e[1])

print(length(e))
print(length(l))

# точка и направляющий вектор
l=[1,-1,2] # прямая
p=[0,0] # точка
def from_line(l,p): # вычисление расстояния между прямой и точкой.
    den = abs(l[0]*p[0]+l[1]*p[1]+l[2])
    nom = math.sqrt(l[0]*l[0]+l[1]*l[1])
    return den/nom

print(from_line(l,p))

# прямоугольник
A=[0,2]
B=[3,1]
P=[A,B] # прямоугольник
# процедура вычисления пощади прямоугольника.
def area(P):
    dx=abs(P[1][0]-P[0][0])
    dy=abs(P[1][1]-P[0][1])
    return dx*dy
print(area(P))

# треугольник
A = [0,0]
B = [1,0]
C = [0,3]

T1 = [A,B,C]
T2 = [[0,2],[-1,4],[2,3]]
# процедура вычисления пощади треугольника.
def area_tr(T):
    A = [T[1][0]-T[0][0], T[1][1]-T[0][1]]
    B = [T[2][0]-T[0][0], T[2][1]-T[0][1]]
    return abs(A[0]*B[1]-A[1]*B[0])/2
print(area_tr(T1))

# СЛУ numpy
# В Python матрицу можно представить как двумерный массив:
A = [[2, 3, -1], [3, -1, 4], [5, -2, 2]]
b = [5, 13, 7]
# Для того чтобы воспользоваться библиотекой Numpy переводим массивы A и b в формат этой библиотеки:
A = np.array(A)
b = np.array(b)
print("Тогда решение системы получаем следующим образом:")
x = np.linalg.inv(A).dot(b)
print(x)
print("или")
x = np.linalg.solve(A,b)
print(x)
# некоторые операции с матрицами
A = np.array([[2, 3, -1], [3, -1, 4], [5, -2, 2]]) # задаем матрицу системы
b = np.array([5, 13, 7]) # правая часть системы
x = np.linalg.inv(A).dot(b) # решение СЛУ методом обратной матрицы
print(x)

#
B = np.array([[0, 2, 4], [2, 0, -1], [1, 2, 6]]) # задаем новую матрицу
C = A*B # поэлементное умножение
print(C)
C = A.dot(B) # матричное умножение
print(C)
C = A + B
print(C) # поэлементное сложение
det = np.linalg.det(A) # определитель матрицы
print(det)
D = A.T # транспонирование матрицы
print(D)
F = np.linalg.inv(A) # вычисление обратной матрицы
print(F)

# файл
data = np.loadtxt("data.txt", delimiter=";")
print(data[:,1:4])

# ЗАДАНИЕ 2. Решение СЛУ
def kramer(_a, _b):
    det_a = np.linalg.det(_a)
    l = len(_a[0])
    if det_a == 0:
        print("Решения не существует (определитель = 0).")
        return
    # print(_a, _b)
    # print("=")
    _x = []
    for i in range(l):
        temp_a = np.copy(_a)
        temp_a[:, i] = _b
        # print(temp_a)
        # print("///")
        temp_det = np.linalg.det(temp_a)
        _x.append(temp_det/det_a)
    return np.array(_x)
print("Задание 2, Решение СЛУ")
for _ in range(1,3+1):
    # mx = np.loadtxt(f"lab0_slu_data{_}.txt",delimiter=";")[0]
    with open(f"lab0_slu_data{_}.txt","r") as f:
        n = int(f.readline())
        A = []
        b = []
        for i in range(0,n):
            a = list(map(int, f.readline().split(";")))
            bx = a[-1]
            a.pop()
            # print(f"A: {a}; b: {bx}")
            A.append(a)
            b.append(bx)
        A = np.array(A)
        b = np.array(b)
        print("встроенная функция numpy")
        print(np.linalg.solve(A, b))
        print("обратная матрица")
        print(np.linalg.inv(A).dot(b))
        print("метод крамера")
        print(kramer(A, b))
    print("---")

print("Задание 3")
with open("lab0_zad3_data.csv", "r") as f:
    n,m = map(int, f.readline().split(";"))
    A = []
    for i in range(n):
        A.append(list(map(int, f.readline().split(";"))))
    A = np.array(A)
    print("Aт*A")
    fs = A.T.dot(A)
    print(fs)
    print("(Aт*A)^-1 * Aт")
    print((np.matrix(fs)**-1).dot(A.T))


