import numpy as np

X = np.array(
    [
        [1,-7],
        [1,-5],
        [1,1],
        [1,5]
    ]
)

Y = np.array(
    [
        [-1],
        [-1],
        [1],
        [1]
    ]
)

w = np.linalg.inv(X.T @ X) @ X.T @ Y

print(w)
x_new = np.array(
    [
        [1],
        [-2]
    ]
)
y_pred = np.sign(x_new.T@w)

print(y_pred)