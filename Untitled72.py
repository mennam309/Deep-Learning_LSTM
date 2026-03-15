#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def tanh(x):
    return np.tanh(x)

x = [1,2,3]

Wf = 0.5
Wi = 0.7
Wo = 0.6
Wc = 0.9

Uf = 0.1
Ui = 0.1
Uo = 0.1
Uc = 0.1

bf = 0
bi = 0
bo = 0
bc = 0

h = 0
c = 0

results = []

for xt in x:
    f = sigmoid(Wf*xt + Uf*h + bf)
    i = sigmoid(Wi*xt + Ui*h + bi)
    c_bar = tanh(Wc*xt + Uc*h + bc)
    c = f*c + i*c_bar
    o = sigmoid(Wo*xt + Uo*h + bo)
    h = o*tanh(c)
    results.append((xt,f,i,c_bar,c,o,h))

Wy = 1.0
by = 0

y_hat = Wy*h + by

print("Step Results")
for r in results:
    print("x:",r[0],"f:",r[1],"i:",r[2],"c_bar:",r[3],"c:",r[4],"o:",r[5],"h:",r[6])

print("Prediction:",y_hat)


# In[ ]:




