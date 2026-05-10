#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('pip install pandas')


# In[ ]:


get_ipython().system('pip install pandas')


# In[ ]:


import pandas as pd

df = pd.read_csv("data.csv")
df.head()


# In[ ]:


df.shape
df.info()
df.describe()


# In[ ]:


df.isnull().sum()


# In[ ]:


df.isnull().sum()


# In[ ]:


df = df.drop(['id'], axis=1)


# In[ ]:


df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})


# In[ ]:


X = df.drop('diagnosis', axis=1)
y = df['diagnosis']


# In[ ]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# In[ ]:


df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')


# In[ ]:


df.isnull().sum()


# In[ ]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# In[6]:


import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='diagnosis', data=df)
plt.title("Diagnosis Distribution")
plt.show()


# In[7]:


plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# In[2]:


import pandas as pd

#Load
df = pd.read_csv("data.csv")

#Cleaning
df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')

#Encoding
df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})

#Features
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

#Scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

#Model (SVM)
from sklearn.svm import SVC

svm_model = SVC()
svm_model.fit(X_train, y_train)

y_pred_svm = svm_model.predict(X_test)

print("OK - SVM trained")


# In[3]:


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred_svm))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_svm))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_svm))


# In[4]:


from sklearn.neural_network import MLPClassifier

nn_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500)

nn_model.fit(X_train, y_train)

y_pred_nn = nn_model.predict(X_test)


# In[5]:


print("Accuracy:", accuracy_score(y_test, y_pred_nn))


# In[8]:


from sklearn.metrics import accuracy_score

print("NN Accuracy:", accuracy_score(y_test, y_pred_nn))


# In[11]:


from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=2, random_state=42)

kmeans.fit(X_scaled)

clusters = kmeans.labels_


# In[12]:


import pandas as pd

comparison = pd.DataFrame({
    'Real': y,
    'Cluster': clusters
})

print(comparison.head(20))


# In[13]:


from sklearn.metrics import accuracy_score

print("Accuracy (normal):", accuracy_score(y, clusters))
print("Accuracy (inverted):", accuracy_score(y, 1 - clusters))


# In[14]:


print(clusters[:20])


# In[ ]:




