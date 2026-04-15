#Multiregressionn  It takes Multiple values TO Predict Outcomes 
# Step 1: Import  All Necesaaries Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load Dataset For training 
df = pd.read_csv("Housing.csv")

print("First 5 rows:")
print(df.head())

# We are Removing All  ull values where 
df = pd.get_dummies(df, drop_first=True)

#We have To target Varibles For Indepenedenty AND dEPENDENT Values 
# Independent variables (X)
X = df[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']]

# Dependent variable (y)
y = df['price']

# here i m categorsising Means Means In X Columns there is some data(independent ) we have to traverse Each Values for 
#training and testing 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Model Training Selecting the model for training Here models started trainining or learning
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Prediction in Y variable i m storing Predicted values that Models Predict
y_pred = model.predict(X_test)

# Step 8: Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MSE:", mse)
print("R2 Score:", r2)

#Now we want To Check It For new values 
# ===== USER INPUT =====
area = float(input("Enter area: "))
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
stories = int(input("Enter stories: "))
parking = int(input("Enter parking: "))

# Convert input into DataFrame (same format as X)
user_data = pd.DataFrame([[area, bedrooms, bathrooms, stories, parking]],
                         columns=['area', 'bedrooms', 'bathrooms', 'stories', 'parking'])

# Predict price
predicted_price = model.predict(user_data)

print("\n🏠 Predicted House Price:", predicted_price[0])