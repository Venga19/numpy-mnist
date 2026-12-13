import cupy as np

N = 60000

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)

with np.load("mnist.npz") as data:
    X_train, y_train = data["x_train"], data["y_train"]
    X_test, y_test = data["x_test"], data["y_test"]

X_train = X_train.reshape(-1,784).T/255.0  #(784,60k)
Y_train = np.eye(10)[y_train].T            #(10,60k)
X_test = X_test.reshape(-1, 784).T/255.0

lr = 1
W = np.zeros((10,784),dtype=float)
b = np.zeros((10,1),dtype=float)

for step in range(1000):
    Z = W @ X_train + b 
    Z = softmax(Z)
    loss = -np.sum(Y_train * np.log(Z))/N
    dZ = (Z-Y_train)/N
    W = W - lr*(dZ@X_train.T)
    b = b - lr*np.sum(dZ,axis=1,keepdims=True)
    if(step%100==0):
        print(f"error: {loss}")

test_out = W @ X_test + b                  
preds = np.argmax(test_out, axis=0)          
accuracy = np.mean(preds == y_test) * 100
print(f"Test Accuracy: {accuracy:.2f}%")
