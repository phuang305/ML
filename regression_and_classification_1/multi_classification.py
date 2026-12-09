import numpy as np
from sklearn.preprocessing import OneHotEncoder
X = np.array(
    [
        [1,1,1],
        [1,-1,1],
        [1,1,3],
        [1,1,0]
    ]
)

# Y_onehot = np.array(
#     [
#         [1,0,0],
#         [0,1,0],
#         [1,0,0],
#         [0,0,1]
#     ]
# )

Y_class = np.array(
    [
        ['cat'],
        ['dog'],
        ['cat'],
        ['rabit']
    ]
)

onehot_encoder = OneHotEncoder(sparse_output=False)
print(Y_class)
Ytr_onehot = onehot_encoder.fit_transform(Y_class)
print(Ytr_onehot)

W = np.linalg.inv(X.T @ X) @ X.T @ Ytr_onehot

print(np.round(W, 4))

x_new = np.array(
    [
        [1],
        [0],
        [-1]
    ]
)

y_pred = x_new.T @ W
print(y_pred)
print(np.argmax(y_pred)+1)

    