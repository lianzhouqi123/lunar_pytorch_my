from DRL_utils import *
import matplotlib.pyplot as plt


load_file_test = "./result/"
name = "3"
gmm_model = GMM_model()
gmm_model.load_model(load_file=load_file_test, name=name)

means = gmm_model.gmm.means_
covariances = gmm_model.gmm.covariances_
weights = gmm_model.gmm.weights_

print("Means:", means)
print("Covariances:", covariances)
print("Weights:", weights)

samples = gmm_model.sample(1000)
# plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, label='Generated Data', c='red')
plt.hist(samples[:, 3], bins=60, alpha=0.7, color='green',
         edgecolor='black', cumulative=False)
plt.show()
