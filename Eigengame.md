# Eigengame
- re-implementation in Python based on XXX (references)


EigenGame is a method of performing principal component analysis developed by DeepMind. The original paper is [here](https://arxiv.org/abs/2102.04152).
I will give a walkthrough of the code, which is shown below: 

```python


import numpy as np

def calc_penalties(data, vectors, index):
    
    vec = vectors[:, index]
    penalties = np.zeros_like(np.dot(data, vectors[:, 0]))
    
    for i in range(index):
        result = np.dot(data, vectors[:, i])
        penalties += (np.dot(np.dot(data, vec), result) /
         np.dot(result, result)
        ) * result

    return penalties 
     
def eigengame(data, n_components, epochs=100, learning_rate=0.1):
    
    dim = data.shape[1]
    vectors = np.ones((dim, n_components))
    for t in range(n_components):
        for epoch in range(epochs):
            rewards = np.dot(data, vectors[:, t])
            penalties = calc_penalties(data, vectors, t)
            
            delta_v = 2*np.dot(data.T, rewards - penalties)
            vectors[:, t] = vectors[:, t] + learning_rate * delta_v
            vectors[:, t] = vectors[:, t] / np.linalg.norm(vectors[:, t])
            
    return vectors
```

eigengame(...) is the main function, while calc_penalties(...) is a helper function used by eigengame(...).