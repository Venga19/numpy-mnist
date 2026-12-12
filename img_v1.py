import numpy as np

with np.load("mnist.npz") as data:
    X_train, y_train = data["x_train"], data["y_train"]
    X_test, y_test = data["x_test"], data["y_test"]

X_train = X_train.reshape(-1,784).T/255.0
Y_train = np.eye(10)[y_train].T
X_test = X_test.reshape(-1, 784).T/255.0

W = np.zeros((10,784),dtype=float)
b = np.zeros((10,1),dtype=float)

lr = 0.01

for step in range(1000):
    forw = W @ X_train + b
    cost = np.mean((Y_train-forw)**2)
    grad_W = (2*(forw-Y_train))@(X_train.T) / 60000
    W = W - lr*grad_W
    grad_b = np.sum(2 * (forw - Y_train), axis=1, keepdims=True) / 60000
    b = b - lr*grad_b
    if(step%100==0):
       print(f"error:{cost}")
 
test_out = W @ X_test + b                  
preds = np.argmax(test_out, axis=0)          
accuracy = np.mean(preds == y_test) * 100
print(f"Test Accuracy: {accuracy:.2f}%")
