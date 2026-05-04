import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv('data/productivity.csv')

# Features and target
X = df[['study_hours','sleep_hours','distractions','exercise']]
y = df['productivity']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model/productivity_model.pkl','wb'))

print("Model trained and saved!")