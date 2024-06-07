Welcome to the DETECTION-OF-DOS-ATTACKS-IN-WSN-USING-MACHINE-LEARNING-TECHNIQUES wiki!
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings("ignore")
%matplotlib inline
df=pd.read_csv("WSN-DS.csv")
df
print(df.columns)
df.rename(columns={"Attack type":"Attack_type"},inplace=True)
print(df['Attack_type'].value_counts())
X=df.iloc[:,:-1].values
def gini_index(y):
_, counts = np.unique(y, return_counts=True)
probs = counts / len(y)
gini = 1 - np.sum(probs**2)
return gini
for i in range(X.shape[1]):
feature_values = X[:, i]
gini = gini_index(feature_values)
print(f'Gini index for feature {i}: {gini}')
df.drop(' DATA_R',axis=1,inplace=True)
df.drop(' dist_CH_To_BS',axis=1,inplace=True)
print(df.isnull().sum())
df['Attack_type']=LabelEncoder().fit_transform(df['Attack_type'])
df.info()
df['Attack_type'].value_counts()
x=df.iloc[:,:-1].values
x=StandardScaler().fit_transform(x)
y=df.iloc[:,-1].values
display(x)
colors = ['red', 'blue', 'green', 'orange', 'purple']
plt.figure(figsize=(7, 7))
for i, attack_type in enumerate(df['Attack_type'].unique()):
subset_df = df[df['Attack_type'] == attack_type]
plt.scatter(subset_df[' Time'], subset_df['Attack_type'], label=attack_type, color=colors[i])
plt.legend(title='Attack Type')
plt.xlabel('Time')
plt.ylabel('Attack Type')
plt.title('Scatter Plot of Attack Types over Time')
plt.show()
colors = ['red', 'blue', 'green', 'orange', 'purple']
plt.figure(figsize=(5, 5))
for i, attack_type in enumerate(df['Attack_type'].unique()):
subset_df = df[df['Attack_type'] == attack_type]
plt.scatter(subset_df[' Is_CH'], subset_df['Attack_type'], label=attack_type, color=colors[i])
plt.legend(title='Attack Type')
plt.xlabel(' Is_CH')
plt.ylabel('Attack Type')
plt.title('Scatter Plot of Attack Types over Is_CH')
plt.show()
corr = df.corr()
plt.figure(figsize=(30,20))
sns.heatmap(corr,annot=True,cmap='flare')
plt.show()
corr.abs()
sns.countplot(data=df,y=df.Attack_type,hue='Attack_type')
display(x)
display(y)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,random_state=0)
print(Counter(y_train))
print(Counter(y_test))
from imblearn.over_sampling import SMOTE
sampler=SMOTE()
x_rs,y_rs=sampler.fit_resample(x_train,y_train)
print(x_rs.shape)
print(Counter(y_rs))
error=[]
from sklearn.neighbors import KNeighborsClassifier
for i in range(1,10,2):
model=KNeighborsClassifier(n_neighbors=i)
model.fit(x_train,y_train)
pred_i=model.predict(x_test)
error.append(np.mean(pred_i != y_test))
plt.figure(figsize=(5,5))
plt.plot(range(1,10,2),error,color='red',linestyle='dashed',marker='o',markerfacecolor='blue',
markersize=10)
plt.title("Error rate in K value")
plt.xlabel("K value")
plt.ylabel("Mean value")
model= KNeighborsClassifier(n_neighbors=5,metric='minkowski',p=2)
model.fit(x_rs,y_rs)
y_predict=model.predict(x_test)
acc=accuracy_score(y_test,y_predict)*100
pre=precision_score(y_test,y_predict,average='weighted')*100
rec=recall_score(y_test,y_predict,average='weighted')*100
f_score=f1_score(y_test,y_predict,average='weighted')*100
print("ACCURACY OF KNN : ",acc)
print("PRECISION OF KNN: ",pre)
print("RECALL OF KNN : ",rec)
print("F1-SCORE OF KNN: ",f_score)
cm=confusion_matrix(y_test,y_predict)
plt.figure(figsize=(5,5))
sns.heatmap(cm,annot=True,fmt="d",cmap='Blues')
plt.title("Confusion matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()
accuracy=[]
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score
for i in range(1,20):
model=DecisionTreeClassifier(max_depth=i,random_state=0)
model.fit(x_train,y_train)
pred=model.predict(x_test)
score=accuracy_score(y_test,pred)
accuracy.append(score)
plt.figure(figsize=(5,5))
plt.plot(range(1,20),accuracy,color='red',linestyle='dashed',marker='o',markerfacecolor='blue,
markersize=10)
plt.title("Finding best MAX_DEPTH")
plt.xlabel("pred")
plt.ylabel("score")
from sklearn.tree import DecisionTreeClassifier
model=DecisionTreeClassifier(criterion='entropy',max_depth=12,random_state=0)
model.fit(x_train,y_train)
y_predict=model.predict(x_test)
y_predict
plt.figure(figsize=(100,100))
plot_tree(model,fontsize=10,filled=True)
plt.show()
acc=accuracy_score(y_test,y_predict)*100
pre=precision_score(y_test,y_predict,average='weighted')*100
rec=recall_score(y_test,y_predict,average='weighted')*100
f_score=f1_score(y_test,y_predict,average='weighted')*100
print("ACCURACY OF DT : ",acc)
print("PRECISION OF DT: ",pre)
print("RECALL OF DT : ",rec)
print("F1-SCORE OF DT: ",f_score)
cm=confusion_matrix(y_test,y_predict)
plt.figure(figsize=(5,5))
sns.heatmap(cm,annot=True,fmt="d",cmap='Blues')
plt.title("Confusion matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()
accuracy=[]
from sklearn.ensemble import RandomForestClassifier
for i in range(1,20):
model=RandomForestClassifier(n_estimators=i,random_state=0)
model.fit(x_train,y_train)
pred=model.predict(x_test)
score=accuracy_score(y_test,pred)
accuracy.append(score)
plt.figure(figsize=(5,5))
plt.plot(range(1,20),accuracy,color='red',linestyle='dashed',marker='o',markerfacecolor='blue'
,markersize=10)
plt.title("Finding No. of trees")
plt.xlabel("pred")
plt.ylabel("score")
model=RandomForestClassifier(n_estimators=10,random_state=0)
model.fit(x_train,y_train)
ypred=model.predict(x_test)
acc=accuracy_score(y_test,ypred)*100
pre=precision_score(y_test,ypred,average='weighted')*100
rec=recall_score(y_test,ypred,average='weighted')*100
f_score=f1_score(y_test,ypred,average='weighted')*100
print("ACCURACY OF RF : ",acc)
print("PRECISION OF RF: ",pre)
print("RECALL OF RF : ",rec)
print("F1-SCORE OF RF: ",f_score)
cm=confusion_matrix(y_test,ypred)
plt.figure(figsize=(5,5))
sns.heatmap(cm,annot=True,fmt="d",cmap='Blues')
plt.title("Confusion matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()
from xgboost import XGBClassifier
model=XGBClassifier(max_depth=10)
model.fit(x_train,y_train)
pred=model.predict(x_test)
acc=accuracy_score(y_test,pred)*100
pre=precision_score(y_test,pred,average='weighted')*100
rec=recall_score(y_test,pred,average='weighted')*100
f_score=f1_score(y_test,pred,average='weighted')*100
print("ACCURACY OF DT : ",acc)
print("PRECISION OF DT: ",pre)
print("RECALL OF DT : ",rec)
print("F1-SCORE OF DT: ",f_score)
cm=confusion_matrix(y_test,pred)
plt.figure(figsize=(5,5))
sns.heatmap(cm,annot=True,fmt="d",cmap='Blues')
plt.title("Confusion matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()

