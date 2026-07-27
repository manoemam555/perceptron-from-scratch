import numpy as np
import matplotlib.pyplot as plt
plt.style.use('dark_background')

np.random.seed(42)
n_samples=50

cats_x1=np.random.uniform(1,5,n_samples)
cats_x2=np.random.uniform(1,5,n_samples)
cats=np.column_stack([cats_x1,cats_x2])
cats_labels= -np.ones(n_samples)

#=================================================

dogs_x1=np.random.uniform(4,8,n_samples)
dogs_x2=np.random.uniform(4,8,n_samples)
dogs=np.column_stack([dogs_x1,dogs_x2])
dogs_labels=np.ones(n_samples)

#=================================================

X = np.vstack([cats,dogs])
y = np.concatenate([cats_labels,dogs_labels])

#=================================================



np.random.seed(2)
w1=np.random.rand(1)[0]
w2=np.random.rand(1)[0]
b=np.random.rand(1)[0]

print(f" w1  : {w1:.2f}")
print(f" w2  : {w2:.2f}")
print(f" bias  : {b:.2f}")

eta=0.01
epochs=1000
errors=np.zeros(epochs)

#=================================================

for i in range(epochs):
    error_count=0
    for j in range(len(X)):
        z = (w1*X[j,0]) + (w2*X[j,1]) + b
        yhat=1 if z>=0 else -1

        # updating the weights
        if yhat != y[j] :
            w1 = w1 + eta * (y[j] - yhat) * X[j,0]
            w2 = w2 + eta * (y[j] - yhat) * X[j,1]
            b = b + eta * (y[j] - yhat )
            error_count+=1
    errors[i] = error_count
    if error_count==0:
        print(f"\nwe stoped after {i} epochs\n")
        break

print(f"final w1  : {w1:.2f}")
print(f"final w2  : {w2:.2f}")
print(f"final bias  : {b:.2f}")

#=================================================

plt.figure(figsize=(20,9) , dpi=100)
plt.subplot(1,2,1)
plt.scatter(cats[:,0] , cats[:,1] , c = 'cyan' , s = 100 , marker='o' , label='cats (-1)')
plt.scatter(dogs[:,0] , dogs[:,1] , c='orange' , s = 100 , marker='s' , label='dogs (1)')

x1_vals = np.linspace(0,9,100)
x2_vals = -(w1 * x1_vals + b) / w2
plt.plot(x1_vals, x2_vals, 'yellow', linewidth=3, label='Decision Boundary', linestyle='--')
plt.legend()
#=================================================
plt.subplot(1,2,2)
plt.plot(range(1,i+2) ,errors[:i+1] , color='red', label='Training Errors')
plt.xlabel("Epoch")
plt.ylabel("Number of Errors")
plt.title("Training Progress")
plt.grid(True , alpha=0.3)
plt.legend()
plt.tight_layout()
# plt.show()

#=================================================

# Testing accuracy
predictions = np.array([1 if (w1 * X[i, 0] + w2 * X[i, 1] + b) >= 0 else -1 for i in range(len(X))])

accuracy = np.mean(predictions == y)

print(f"the model accuracy : {accuracy *100} %")

#=================================================

def predict(x1,x2):
    z = w1*x1 + w2*x2 + b
    if z >=0 :
        return 1
    else :
        return -1

x1 = float(input("\nEnter weight : "))
x2 = float(input("\nEnter height : "))

user_predection=predict(x1,x2)

if user_predection== -1:
    print("Prediction : Cat 🐱")
else:
    print("Prediction : Dog 🐶")