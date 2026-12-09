import numpy as np

# a = np.array([[100,6],[6,4]])
# b = np.array(
#     [[1,1,1,1],
#      [-7,-5,1,5]]
# )
# c = np.array(
#     [[-6],[-4],[-1],[4]]
# )

# d = 1/364 * a @ b @ c
# print(d)

# X = np.array(
#     [[1,-7],
#      [1,-5],
#      [1,1],
#      [1,5]]
# )

# y = np.array(
#     [[-6],[-4],[-1],[4]]
# )

# w = np.linalg.inv(X.T @ X)@(X.T)@y
# print(w)

# print(np.array([1,-2])@w)

X = np.array(
    [
        [1,1,1],
        [1,-1,1],
        [1,1,3],
        [1,1,0]
    ]
)

y = np.array(
    [
        [1,1],
        [0,1],
        [2,-1],
        [-1,3]
    ]
)

w = np.linalg.inv(X.T @ X)@(X.T)@y

print(w)