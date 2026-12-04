Implementation-of-SVM-For-Spam-Mail-Detection
AIM:
To write a program to implement the SVM For Spam Mail Detection.

Equipments Required:
Hardware – PCs
Anaconda – Python 3.7 Installation / Jupyter notebook
Algorithm
Import the required Python libraries.

Load the spam mail dataset (spam.csv).

Select the relevant columns (message and label).

Encode the class labels (spam = 1, ham = 0).

Visualize the distribution of spam and ham emails.

Separate features (email text) and target labels.

Split the dataset into training and testing sets.

Convert text data into numerical features using TF-IDF.

Initialize the Support Vector Machine classifier.

Define hyperparameters and perform Grid Search for tuning.

Train the SVM model using the best parameters.

Predict the class labels for test data.

Evaluate the model using accuracy, confusion matrix, and classification report.

Program:
Program to implement SVM for Spam Mail Detection with Visualization
Developed by: YUVARAJ K
Register number: 212224250022
# 1. Import Required Libraries
import chardet
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Detect File Encoding
file_path = "spam.csv"   # use "/content/spam.csv" for Colab

with open(file_path, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

print("Detected Encoding:", result)

# 3. Load Dataset
data = pd.read_csv(file_path, encoding=result['encoding'])

# 4. Basic Data Exploration
print(data.head())
print(data.info())
print(data.isnull().sum())

# 5. Visualization: Spam vs Ham Distribution
plt.figure(figsize=(5,4))
sns.countplot(x=data['v1'])
plt.title("Distribution of Spam and Ham Messages")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()

# 6. Message Length Visualization
data['msg_length'] = data['v2'].apply(len)

plt.figure(figsize=(6,4))
sns.histplot(data=data, x='msg_length', hue='v1', bins=50, kde=True)
plt.title("Message Length Distribution (Spam vs Ham)")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.show()

# 7. Feature and Target Selection
x = data['v2'].values     # messages
y = data['v1'].values     # labels

# 8. Train-Test Split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)

# 9. Text Vectorization (Bag of Words)
cv = CountVectorizer()
x_train_vec = cv.fit_transform(x_train)
x_test_vec = cv.transform(x_test)

# 10. Initialize and Train SVM
svc = SVC(kernel='linear')
svc.fit(x_train_vec, y_train)

# 11. Prediction
y_pred = svc.predict(x_test_vec)

# 12. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 13. Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title("Confusion Matrix – SVM Spam Detection")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()

Output:
image f1704537-0707-4d13-9475-854c930bc6e3 ea1e03cd-4d2b-4852-8856-86e45d04c6d9 image 7fc6e378-1410-4359-ab60-be46bd99fbae
Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.

About
No description, website, or topics provided.
Resources
Readme
License
Activity
Stars
0 stars
Watchers
0 watching
Forks
1 fork
Report repository
Releases
No releases published
Packages
No packages published
Contributors
No
