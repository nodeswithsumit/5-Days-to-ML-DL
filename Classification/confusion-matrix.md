# Lesson Plan: Understanding the Confusion Matrix

## 1. Introduction: The "Fire Alarm" Analogy
Before looking at the math, think of a **Smoke Detector**.

* **Goal:** Ring when there is a fire, stay silent when there is no fire.
* **The Mistakes:**
    * **The Annoyance:** The alarm goes off while you are just cooking toast (False Alarm).
    * **The Disaster:** There is a real fire, but the alarm stays silent (Missed Detection).

---

## 2. The Matrix Structure
A Confusion Matrix is a table used to describe the performance of a classification model.

| | Predicted: NO | Predicted: YES |
| :--- | :--- | :--- |
| **Actual: NO** | **True Negative (TN)** <br> (Correctly ignored) | **False Positive (FP)** <br> (Type I Error) |
| **Actual: YES** | **False Negative (FN)** <br> (Type II Error) | **True Positive (TP)** <br> (Correctly caught) |



---

## 3. Key Performance Metrics
We use the numbers from the matrix to calculate how "smart" our model actually is.

### A. Accuracy
The overall correctness of the model.
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

### B. Precision (Quality)
"When the model predicts 'YES', how often is it actually right?"
$$\text{Precision} = \frac{TP}{TP + FP}$$

### C. Recall (Sensitivity / Quantity)
"Out of all the actual 'YES' cases, how many did the model manage to find?"
$$\text{Recall} = \frac{TP}{TP + FN}$$

---

## 4. Implementation in Python
Using `scikit-learn`, we can generate a matrix in seconds.

```python
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Actual labels (e.g., 1 = Disease, 0 = Healthy)
y_true = [0, 1, 0, 1, 0, 1, 1, 0, 0, 1]
# Model predictions
y_pred = [0, 1, 0, 0, 0, 1, 1, 1, 0, 1]

# Generate matrix
cm = confusion_matrix(y_true, y_pred)

# Visualizing with Seaborn
sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap')
plt.show()

# Print detailed metrics
print(classification_report(y_true, y_pred))