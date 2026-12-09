import numpy as np
from sklearn.preprocessing import PolynomialFeatures
X = np.array(
    [
        [1,1],
        [-1,1],
        [1,-1],
        [-1,-1]
    ]
)

Y = np.array(
    [
        [1],
        [-1],
        [-1],
        [1]
    ]
)

order = 2
poly = PolynomialFeatures(order)
p = poly.fit_transform(X)
print(p)

w_dual = p.T @ np.linalg.inv(p @ p.T) @ Y
print(np.round(w_dual,4))

x_new = np.array(
    [
        [0.2,0.5]
    ]
)

p_new = poly.fit_transform(x_new)
y_pred = p_new @ w_dual

print(np.sign(y_pred))