import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

students = pd.read_csv("StudentsPerformance_with_headers.csv") # Dataset read

# print(students.head(n)) # Return the first 5 rows of the DataFrame, where n 1...n
# print(students.tail(n)) # Return the last 5 rows of the DataFrame, where n 1...n

# print(students) # Return all rows of the DataFrame

# print(students.dtypes) # Return the data type

# Choosing the columns to correlate
students_partial = students[["Cumulative grade point average in the last semester (/4.00)",
                             "Expected Cumulative grade point average in the graduation (/4.00)"]]

# print(students_partial.head(10))

# print(students_partial.plot()) # Create a graphical presentation
# plt.show() # Show the results

# print(students_partial["Weekly study hours"].plot())
# plt.show()

# axs = students_partial.plot.area(figsize=(12, 4), subplots=True) # Visualize the data in separate plots
# plt.show()

X = students_partial.drop("Expected Cumulative grade point average in the graduation (/4.00)", axis=1) # Drop others columns, except "Expected Cumulative grade point average in the graduation (/4.00)"
y = students_partial["Expected Cumulative grade point average in the graduation (/4.00)"] # Create a column to receive new data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # Separate the data that will be trained

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Normalizing the data
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(random_state=42) # Choosing the training method
model.fit(X_train_scaled, y_train) # Training the data

y_pred = model.predict(X_test_scaled) # Receving the predicted data

# Printing infos about the training
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))