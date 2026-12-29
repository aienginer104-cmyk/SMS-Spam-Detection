import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from sklearn.model_selection import train_test_split



df =pd.read_excel(r"C:\Users\NCS B1\Desktop\dataset\SMS_Spam_Detection_Clean.xlsx")
print(df.shape)
print(df.isnull().sum())
df.drop_duplicates(inplace=True)
df.reset_index(drop=True,inplace=True)
df.info()



x =df.drop("label",axis=1)
y =df["label"]

xtrain,xtest,ytrain,ytest =train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)




pre =ColumnTransformer(transformers=[
    ("Tfid",TfidfVectorizer(),"message")
])

model =Pipeline(steps=[
    ("PRE",pre),
    ("Model",LogisticRegression(max_iter=1000,class_weight="balanced"))
])

model.fit(xtrain,ytrain)
ypred =model.predict(xtest)

print("Accuracy Score :",accuracy_score(ytest,ypred))
print("Classification Reports :",classification_report(ytest,ypred))
print("Confusing Metrix",confusion_matrix(ytest,ypred))

message =input("Enter Your Message:")


new_version =pd.DataFrame({
    "message":[message]
})

prediction =model.predict(new_version)
print("Prediction :",prediction)
joblib.dump(model, "spam_model.joblib")
print("\nModel successfully saved as 'spam_model.joblib'!")

loaded_model = joblib.load("spam_model.joblib")
