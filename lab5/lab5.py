import numpy as np
import matplotlib.pyplot as plt


def f(x, a, sigma):
    return np.exp((-(x-a)**2)/(2*sigma**2))/(sigma*np.sqrt(2*np.pi))


# статистический ряд по интервалам: середины интервалов и частоты
def ryad(X, gr):
    Ys = (gr[:-1] + gr[1:]) / 2
    Ns = np.zeros(len(Ys))
    for x in X:
        i = int(np.searchsorted(gr, x, side='right')) - 1
        Ns[min(max(i, 0), len(Ys) - 1)] += 1
    return Ys, Ns


# 1
napr = ['Прикладная информатика', 'Биология', 'Статистика']
D = []
with open('abit.csv', 'r') as csvfile:
    for i in csvfile.readlines():
        D.append(np.array(list(map(float, i.split(',')))))

gr = np.linspace(0, 100, 11)
fig, ax = plt.subplots(3, 3, figsize=(14, 10))
for k in range(len(D)):
    Y = np.sort(D[k])
    Ys, Ns = np.unique(Y, return_counts=True)
    N = np.sum(Ns)
    print(napr[k])
    print('Варианты:', Ys)
    print('Частоты:', Ns)
    print('Отн. частоты:', np.round(Ns/N, 3))
    mean = np.sum(Ys*Ns)/N
    disp = np.sum(Ys*Ys*Ns)/N - mean**2
    sigma = np.sqrt(disp)
    moda = Ys[np.argmax(Ns)]
    R = np.max(Ys) - np.min(Ys)
    n = len(Y)
    if n % 2 == 1:
        median = Y[n//2]
    else:
        median = (Y[n//2-1] + Y[n//2])/2
    coef_var = 100*sigma/mean
    print('Среднее: ', mean)
    print('Дисперсия: ', disp)
    print('Средн. квад. откл: ', sigma)
    print('Мода: ', moda)
    print('Медиана: ', median)
    print('Размах: ', R)
    print('Коэф. вариации: ', coef_var, '%')

    Yi, Ni = ryad(Y, gr)
    print('Интервалы:', gr)
    print('Частоты:', Ni)
    print('Отн. частоты:', Ni/N)
    print()
    ax[k][0].bar(Yi, Ni, width=10, color='g', edgecolor='k')
    ax[k][0].set_title(napr[k] + ': гистограмма')
    ax[k][1].plot(Yi, Ni, 'ro')
    ax[k][1].plot(Yi, Ni, color='b')
    ax[k][1].set_title('полигон частот')
    ax[k][2].step(gr, np.append(0, np.cumsum(Ni)/N), where='post')
    ax[k][2].set_title('функция распределения')
    for a in ax[k]:
        a.set_xticks(gr)
plt.tight_layout()
plt.show()

# 2 1)
d = np.loadtxt('data_temp.csv', delimiter = ',')
data = d[:, 1:13]
full = np.all(data != 999.9, axis=1)   # годы без пропусков
years = d[full, 0].astype(int)
T = np.mean(data[full], axis=1)
plt.plot(years, T, 'o-')
plt.xlabel('Год')
plt.ylabel('Средняя температура')
plt.show()

gr = np.linspace(np.min(T), np.max(T), 11)
Ys, Ns = ryad(T, gr)
N = np.sum(Ns)
h = gr[1] - gr[0]
mean = np.sum(Ys*Ns)/N
sigma = np.sqrt(np.sum(Ys*Ys*Ns)/N - mean**2)
print('Среднегодовые температуры')
print('Частоты:', Ns)
print('Среднее: ', mean)
print('Средн. квад. откл: ', sigma)
d = np.abs(T - mean)
print('Минимально отличается:', years[np.argmin(d)], T[np.argmin(d)])
print('Максимально отличается:', years[np.argmax(d)], T[np.argmax(d)])
Yn = np.linspace(gr[0], gr[-1], 40)
plt.plot(Ys, Ns, 'ro')
plt.plot(Ys, Ns, label='полигон частот')
plt.plot(Yn, f(Yn, mean, sigma)*N*h, label='норм. распр.')   # *N*h - перевод плотности в частоты
plt.legend()
plt.show()

# 2 2)
mes = ['Янв', 'Фев', 'Мар', 'Апр', 'Май', 'Июн', 'Июл', 'Авг', 'Сен', 'Окт', 'Ноя', 'Дек']
for var in ['a', 'b']:
    fig, ax = plt.subplots(3, 4, figsize=(16, 10))
    print('Вариант', var)
    for m in range(12):
        X = data[:, m]
        X = X[X != 999.9]
        if var == 'a':
            gr = np.linspace(np.min(X), np.max(X), 11)
        else:
            gr = np.arange(-20, 31, 5)
        Ys, Ns = ryad(X, gr)
        N = np.sum(Ns)
        h = gr[1] - gr[0]
        mean = np.sum(Ys*Ns)/N
        sigma = np.sqrt(np.sum(Ys*Ys*Ns)/N - mean**2)
        print(mes[m], 'частоты:', Ns, 'отн. частоты:', np.round(Ns/N, 3), 'среднее:', round(mean, 2), 'сигма:', round(sigma, 2))
        Yn = np.linspace(gr[0], gr[-1], 40)
        a = ax[m // 4][m % 4]
        a.plot(Ys, Ns/N, 'ro')
        a.plot(Ys, Ns/N)
        a.plot(Yn, f(Yn, mean, sigma)*h)
        a.set_title(mes[m])
    plt.tight_layout()
    plt.show()
