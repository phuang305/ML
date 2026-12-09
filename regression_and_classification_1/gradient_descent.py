import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

#generating the data
np.random.seed(42)
m=1000
X = np.random.rand(m,1) * 100
print(X.shape)
Y = X * 3 - 35 + np.random.rand(m,1) * 2
print(Y.shape)

#splitting the data
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X,Y, test_size=0.2, random_state=42
)

X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp,Y_temp, test_size=0.5, random_state=42
)

print(X_train.shape)
print(Y_train.shape)
print(X_val.shape)
print(Y_val.shape)
print(X_test.shape)
print(Y_test.shape)

#standardization
scalar_x = StandardScaler()
scalar_y = StandardScaler()
scalar_y_val = StandardScaler()
X_train_scaled = scalar_x.fit_transform(X_train)
X_val_scaled = scalar_x.transform(X_val)
X_test_scaled = scalar_x.transform(X_test)
X_new = np.concatenate((np.ones((X_train_scaled.shape[0],1)), X_train_scaled), axis=1)
X_val_new = np.concatenate((np.ones((X_val.shape[0],1)), X_val_scaled), axis=1)
X_test_new = np.concatenate((np.ones(X_test_scaled.shape[0],1), X_test_scaled), axis=1)
print(X_new.shape)
print(X_val_new.shape)
Y_train_scaled = scalar_y.fit_transform(Y_train)
Y_val_scaled = scalar_y_val.fit_transform(Y_val)
print(Y_val_scaled.shape)
lrs = [0.01,0.1,1]

#gradient descent calculation
lambdas = [0.1,1,10]
for lr in lrs:
    for lam in lambdas:
        #initialize the weight and learning rate
        w = np.array(
            [
                [0.1],
                [0.1]
            ]
        )
        n_iteration = 50
        while n_iteration>0:
            pred = X_new @ w
            gradient = 2/m*(X_new.T @ X_new @ w - X_new.T @ Y_train_scaled)+ lam * w 
            if np.linalg.norm(lr * gradient) / np.linalg.norm(w) < 0.001:
                break
            w = w - lr * gradient
            n_iteration-=1
        print(f"lr = {lr}, lam = {lam}, mse = {mean_squared_error(Y_val_scaled, X_val_new @ w):.4f}")

lr = 1
lam = 0.1
n_iteration = 100
w = np.array(
    [
        [0.1],
        [0.1]
    ]
)
while n_iteration>0:
    pred = X_new @ w
    gradient = 2/m*(X_new.T @ X_new @ w - X_new.T @ Y_train_scaled)+ lam * w 
    if np.linalg.norm(lr * gradient) / np.linalg.norm(w) < 0.001:
        break
    w = w - lr * gradient
    n_iteration-=1

Y_pred_scaled = X_test_new @ w
Y_pred

        