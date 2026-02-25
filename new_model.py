
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

heart_data = pd.read_csv('datasets/heart.csv')
x = heart_data.drop('target',axis = 1)
y = heart_data['target']
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
heart_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42
)
heart_model.fit(x_train,y_train)
y_pred = heart_model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Heart Model Accuracy: {accuracy*100:.2f}%")
joblib.dump(heart_model,'heart_model.joblib')
joblib.dump(accuracy,'heart_accuracy.joblib')
print('HEART MODEL SAVED!')

parkinsons_data = pd.read_csv('datasets/parkinsons.csv')
if 'name' in parkinsons_data.columns:
    parkinsons_data = parkinsons_data.drop(columns=['name'])
x = parkinsons_data.drop(columns=['status'],axis =1)
y = parkinsons_data['status']
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=2,stratify=y)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
parkinsons_model = SVC()
parkinsons_model.fit(x_train,y_train)
y_pred = parkinsons_model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Parkinsons Model Accuracy: {accuracy*100:.2f}%")
joblib.dump(parkinsons_model,'parkinsons_model.joblib')
joblib.dump(scaler,'parkinsons_scaler.joblib')
joblib.dump(accuracy,'parkinsons_accuracy.joblib')
print('PARKINSONS MODEL TRAINED & SAVED!')

breast_data = pd.read_csv('datasets/breast-cancer.csv')
if 'id' in breast_data.columns:
    breast_data = breast_data.drop(columns=['id'])
x = breast_data.drop('diagnosis',axis=1)
y = breast_data['diagnosis']
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=2,stratify=y)
breast_model = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=10000))
])
breast_model.fit(x_train,y_train)
y_pred = breast_model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Breast Cancer Model Accuracy: {accuracy*100:.2f}%")
joblib.dump(breast_model,'breast_cancer_model.joblib')
joblib.dump(accuracy,'breast_accuracy.joblib')
print('BREAST CANCER MODEL SAVED!')
