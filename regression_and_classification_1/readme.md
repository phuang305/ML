## onehotencoding的作用是给文字的class转化成onehotencoding

```python 
from sklearn.preprocessing import OneHotEncoding
onehot_encoder = OneHotEncoder(sparse_output=False)
print(Y_class)
Ytr_onehot = onehot_encoder.fit_transform(Y_class)
print(Ytr_onehot)
```
我们会得到这样的输出结果
```bash

[['cat']
 ['dog']
 ['cat']
 ['rabit']]
[[1. 0. 0.]
 [0. 1. 0.]
 [1. 0. 0.]
 [0. 0. 1.]]

 ```

 ## polynomial regression
 ### 使用sklearn.preprocessing.PolynomialFeatures
 ``` python
from sklearn.preprocessing import PolynomialFeatures

order = 2
poly = PolynomialFeatures(order)
p = poly.fit_transform(X)
print(p)
 ```

 ## linear algebra
 ### 一些np.linalg小记录
 ``` python
import numpy as np
np.linalg.norm(w)
#算的是一个向量的norm
```

## gradient descent
### 调参:一般做完标准化之后就可以在这个区间内找超参数
``` python
lambdas = [0.1,1,10]
lr = 0.1
```
#### 标准化
``` python
from sklearn.preprocessing import StandardScaler
#standardization
scalar = StandardScaler()
X_train = scalar.fit_transform(X)
X_new = np.concatenate((np.ones((m,1)), X_train), axis=1)
print(X_new.shape)
Y_train = scalar.fit_transform(Y)
```