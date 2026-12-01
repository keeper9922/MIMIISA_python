import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as st
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, mean_squared_error

# zad1:
data = np.loadtxt('data-hubble.csv', delimiter = ' ')
X = data[:,1].reshape(-1, 1)
Y = data[:,0]
reg = linear_model.LinearRegression()
reg.fit(X,Y)
a = np.append([reg.intercept_], reg.coef_)
print(a)
plt.plot(X, Y, 'ro')
Xl = np.linspace(min(X), max(X), 10)
Yl = a[0] + a[1]*Xl
plt.plot(Xl, Yl)
plt.show()

# zad2:
# replace 999.9
def read_data(filename):
    data = np.loadtxt(filename, delimiter=';')
    orig = data.copy()
    for j in range(data.shape[1]):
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

data = read_data('data_t.csv')
X = np.array([_ for _ in range(1938, 2026+1)]).reshape(-1, 1)
months = ['янв', 'фев', 'мар', 'апр', 'май', 'июн', 'июл', 'авг', 'сен', 'окт', 'ноя', 'дек']
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)
fig, axs = plt.subplots(3, 4)
for m in range(12):
    Y = data[:,m]
    reg = linear_model.LinearRegression()
    reg.fit(X_poly, Y)
    a = np.append([reg.intercept_], reg.coef_)
    print(months[m], a)
    ax = axs[m//4][m%4]
    ax.plot(X, Y, 'ro', ms=3)
    Xl = np.linspace(min(X), max(X), 10)
    Yl = a[0] + a[1]*Xl + a[2]*Xl**2
    ax.plot(Xl, Yl)
    ax.set_title(months[m])
plt.show()

# zad3:
data = np.loadtxt('Iris.csv', delimiter = ',')
X = data[:,0:-1]
Y = data[:,-1]
X_train, X_test, y_train, y_test = (
    train_test_split(X, Y, test_size=0.2))
classifiers = [
    ('KNN', KNeighborsClassifier(n_neighbors=5)),
    ('NaiveBayes', GaussianNB()),
    ('DecisionTree', DecisionTreeClassifier()),
    ('LogisticRegression', LogisticRegression(max_iter=1000)),
    ('SVM', SVC()),
]
for name, classifier in classifiers:
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(name, "MAE: ", mae, "MSE: ", mse)

# zad4:
data = pd.read_csv('balli.csv')
names = {'pi': 'Прикладная информатика', 'bio': 'Биология', 'stat': 'Статистика'}
bins = range(0, 101, 10)
for col in data.columns:
    X = data[col].dropna()
    print(names[col])
    Frec = X.value_counts(bins=bins, sort=False)
    Frec_norm = X.value_counts(bins=bins, sort=False, normalize=True)
    print(pd.DataFrame({'n': Frec, 'w': Frec_norm}))

    mean = X.mean()
    disp = X.var()
    sigma = X.std()
    moda = X.mode()
    R = X.max() - X.min()
    median = X.median()
    coef_var = 100*sigma/mean
    print('Среднее: ',mean)
    print('Дисперсия: ',disp)
    print('Средн. квад. откл: ',sigma)
    print('Мода: ',moda.to_list())
    print('Размах: ',R)
    print('Медиана: ', median)
    print('Коэф. вариации: ', coef_var, '%')

    mid = np.array([b + 5 for b in bins[:-1]])
    right = np.array(bins[1:])
    Yn = np.linspace(0, 100, 100)
    fig, axs = plt.subplots(1, 3)
    fig.suptitle(names[col])
    axs[0].bar(mid, Frec, width=9, color='g')
    axs[0].set_xticks(bins)
    axs[0].set_title('Гистограмма частот')
    axs[1].plot(mid, Frec_norm, '-o', color="blue")
    axs[1].plot(Yn, st.norm.pdf(Yn, mean, sigma)*10, color="red")
    axs[1].set_xticks(bins)
    axs[1].set_title('Полигон отн. частот')
    axs[2].plot(right, Frec_norm.cumsum(), '-o', color="blue")
    axs[2].plot(Yn, st.norm.cdf(Yn, mean, sigma), color="red")
    axs[2].set_xticks(bins)
    axs[2].set_title('Функция распределения')
    plt.show()
