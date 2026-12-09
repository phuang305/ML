import numpy as np

X = np.array([
    [1,-7],
    [1,-5],
    [1,1],
    [1,5]
])

Y = np.array([-6,-4,-1,4])
print(X)
print(Y)

Z = np.array([[-1],[1],[2],[3]])
print(np.concatenate((X,Z),axis=1))

rank = np.linalg.matrix_rank(np.concatenate((X,Z),axis=1))
print(rank)