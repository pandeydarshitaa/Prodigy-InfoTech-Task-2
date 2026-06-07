import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df=pd.read_csv("train.csv")
#Basic inspection
print(df.head(),'\n')
print(df.info(),'\n')
print(df.describe(),'\n')
print(df.isnull().sum(),'\n')
#Data Cleaning
df['Age']=df.groupby('Sex')['Age'].transform(lambda x:x.fillna(x.median()))
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df.drop("Cabin", axis=1, inplace=True)
#Data Visualization 1
plt.figure(figsize=(6,4))
df["Survived"].value_counts().plot(kind="bar")
plt.title("Survival Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()
#Data Visualization 2
plt.figure(figsize=(6,4))
pd.crosstab(df["Sex"], df["Survived"]).plot(kind="bar")
plt.title("Gender vs Survival")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()
#Data Visualization 3
plt.figure(figsize=(6,4))
pd.crosstab(df["Pclass"], df["Survived"]).plot(kind="bar")
plt.title("Passenger Class vs Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.show()
#Data Visualization 4
plt.figure(figsize=(6,4))
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()
#Data Visualization 5
plt.figure(figsize=(6,4))
plt.hist(df["Fare"], bins=20)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()
