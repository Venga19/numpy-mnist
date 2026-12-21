import cupy as np
import math

N = 60000

def softmax(Z):
    Z_exp = np.exp(Z-np.max(Z,axis=0,keepdims=True))
    return Z_exp/np.sum(Z_exp,axis=0,keepdims=True)

with np.load("mnist.npz") as data:
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_test = data["x_test"]
    y_test = data["y_test"]

x_train = x_train.reshape(-1,784).T/255.0
x_test = x_test.reshape(-1,784).T/255.0
y_int = np.eye(10)[y_train].T

lr = 1
W1 = np.random.randn(67,784,dtype = np.float32) * math.sqrt(2/784)  
W2 = np.random.randn(10,67,dtype = np.float32) * math.sqrt(2/67)
B1 = np.zeros((67,1),dtype=np.float32)
B2 = np.zeros((10,1),dtype=np.float32)

for step in range(0,1000):
    Z1 = W1 @ x_train + B1
    A1 = np.maximum(Z1,0)  
    Z2 = W2 @ A1 + B2
    Y_cap = softmax(Z2)
    cost = -np.sum(y_int * np.log(Y_cap))/N

    grad_Z2 = (Y_cap-y_int)/N
    grad_W2 = (grad_Z2 @ A1.T)
    grad_B2 = (np.sum(grad_Z2,axis=1,keepdims=True))
    grad_Z1 = ((Z1>0) * (W2.T @ ((Y_cap-y_int)/N)))
    grad_W1 = grad_Z1 @ x_train.T
    grad_B1 = np.sum(grad_Z1,axis=1,keepdims=True)

    W1 = W1 - lr*grad_W1
    W2 = W2 - lr*grad_W2
    B1 = B1 - lr*grad_B1
    B2 = B2 - lr*grad_B2

    if(step%100==0):
        print(cost)

y_pred = softmax(W2@np.maximum((W1@x_test+B1),0)+B2)
y_pred = np.argmax(y_pred,axis=0,keepdims=True)
accuracy = np.mean(y_pred==y_test) * 100
print(accuracy)
