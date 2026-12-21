import cupy as np
import math

N = 60000

def softmax(z):
    exp_z = np.exp(z - np.max(z,axis=0,keepdims=True))
    return exp_z/np.sum(exp_z,axis=0,keepdims=True)

with np.load("mnist.npz") as data:
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_test = data["x_test"]
    y_test = data["y_test"]

batch_size = 64
lr = 0.1
epochs = 18
x_train = x_train.reshape(-1,784).T/255.0
x_test = x_test.reshape(-1,784).T/255.0
y_train = np.eye(10)[y_train].T

W1 = np.random.randn(67,784) * math.sqrt(2/784)
W2 = np.random.randn(10,67) * math.sqrt(2/67)
B1 = np.zeros((67,1),dtype=np.float32)
B2 = np.zeros((10,1),dtype=np.float32)

for epoch in range(1,epochs+1):
    perm = np.random.permutation(N)
    x_rand = x_train[:,perm]
    y_rand = y_train[:,perm]
    for start in range(0,((N//batch_size)*batch_size)+1,batch_size):
        if(start == (N//batch_size)*batch_size):
            x_in = x_rand[:,start:]
            y_in = y_rand[:,start:]
        else:
            x_in = x_rand[:,start:start+batch_size]
            y_in = y_rand[:,start:start+batch_size]
        Z1 = W1@x_in + B1
        A1 = np.maximum(W1@x_in + B1,0)
        y_cap = softmax(W2@(A1) + B2)
        dZ2 = (y_cap-y_in)/ x_in.shape[1]
        dZ1 = (Z1>0)*(W2.T@dZ2)
        dW1 = dZ1@x_in.T
        dB1 = np.sum(dZ1,axis=1,keepdims=True)
        dW2 = dZ2@A1.T
        dB2 = np.sum(dZ2,axis=1,keepdims=True)
        W1 = W1 - lr*dW1
        W2 = W2 - lr*dW2
        B1 = B1 - lr*dB1
        B2 = B2 - lr*dB2
    y_pred = softmax(W2@(np.maximum(W1@x_test+B1,0))+B2)
    y_pred = np.argmax(y_pred,axis=0,keepdims=True)
    accuracy = np.mean(y_pred==y_test) * 100
    print(f"ACCURACY = {accuracy}%")