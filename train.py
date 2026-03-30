import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
df = pd.read_csv("data.csv")

# data encoding
encoders = {}
for col in ["eye_contact", "write_notes", "posture", "attentive"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    
# Split data
X = df.drop("attentive", axis=1)
y = df["attentive"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Save model + encoders
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))

print("Model trained and saved successfully!")

y_pred= model.predict(X_test)
acc= accuracy_score(y_test,y_pred)
print(f"Accuracy:{acc:.2f}")