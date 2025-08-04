# Loading Titanic dataset
import pandas as pd
data = pd.read_csv("C:\\Users\\explo\\Downloads\\archive\\Titanic-Dataset.csv")
print(data.head())
print(data.info())
print(data.describe())

# Handling missing values
print(data.isnull().sum())
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])
data.drop('Cabin', axis=1, inplace=True)

# Encoding categorical variables
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
data['Sex'] = le.fit_transform(data['Sex'])
data = pd.get_dummies(data, columns=['Embarked'], drop_first=True)

# Normalizing numerical features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data[['Age', 'Fare']] = scaler.fit_transform(data[['Age', 'Fare']])

# Removing outliers from Fare
import seaborn as sns
import matplotlib.pyplot as plt
sns.boxenplot(x=data['Fare'])
plt.show()

q1 = data['Fare'].quantile(0.25)
q3 = data['Fare'].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr
data = data[(data['Fare'] >= lower_bound) & (data['Fare'] <= upper_bound)]

# Saving cleaned data
data.to_csv('titanic_cleaned.csv', index=False)
