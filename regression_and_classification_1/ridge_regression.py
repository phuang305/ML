import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import ridge_regression
np.random.seed(42)
m = 10
d = 5
X = np.random.rand(m,d) * 100
print(X.shape)

w = np.array(
    [
        [0.3],
        [1],
        [3],
        [-3.4],
        [0.7]
    ]
)
true_bias = 20
Y = X @ w + true_bias + np.random.randn() * 15
print(Y)
scalar = StandardScaler()
x_scaled = scalar.fit_transform(X)
x_scaled = np.hstack([np.ones((10, 1)), x_scaled]) # shape: (10, 6)

for lambdas in [0,1,10,100]:
    w_star = x_scaled.T @ np.linalg.inv(x_scaled @ x_scaled.T + lambdas * np.identity(10)) @ Y
    #print(np.round(w_star, 2))
    y_pred = x_scaled @ w_star
    # print(y_pred)
    # print(Y) 
    print(f"lambda = {lambdas} : {mean_squared_error(Y, y_pred)}")

