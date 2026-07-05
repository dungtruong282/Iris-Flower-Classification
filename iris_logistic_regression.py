import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
)  # Thử nhiều tham số và tìm ra mô hình tốt nhất.
from sklearn.preprocessing import StandardScaler  # Chuẩn hóa dữ liệu.

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# lấy dữ liệu iris từ sklearn
iris = load_iris()

# Chuyển dữ liệu thành DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Thêm cột target
df["target"] = iris.target


# ============================================================
# 3. KHÁM PHÁ DỮ LIỆU
# ============================================================

print("\n===== 5 DÒNG DỮ LIỆU ĐẦU TIÊN =====")
print(df.head())


print("\n===== KÍCH THƯỚC DỮ LIỆU =====")
print(df.shape)


print("\n===== THÔNG TIN DỮ LIỆU =====")
df.info()


print("\n===== THỐNG KÊ DỮ LIỆU =====")
print(df.describe())


print("\n===== KIỂM TRA DỮ LIỆU THIẾU =====")
print(df.isnull().sum())


print("\n===== SỐ LƯỢNG CỦA TỪNG LOÀI HOA =====")
print(df["target"].value_counts())


print("\n===== TÊN CÁC LOÀI HOA =====")
print(iris.target_names)

# tach dữ liệu thành X và y
X = iris.data
print("\n===== KÍCH THƯỚC X =====")
print(X.shape)

y = iris.target
print("\n===== KÍCH THƯỚC y =====")
print(y.shape)

# Chia dữ liệu thành tập train và test với tỷ lệ 80% train và 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)  # stratify=y để đảm bảo rằng tỷ lệ của các lớp trong tập train và test giống nhau.


print("\n===== KÍCH THƯỚC TẬP TRAIN =====")

print("X_train:", X_train.shape)

print("y_train:", y_train.shape)


print("\n===== KÍCH THƯỚC TẬP TEST =====")

print("X_test:", X_test.shape)

print("y_test:", y_test.shape)

# Chuẩn hóa dữ liệu bằng StandardScaler
scaler = StandardScaler()

# Học giá trị trung bình và độ lệch chuẩn từ tập Train
X_train_scaled = scaler.fit_transform(X_train)

# Chỉ sử dụng thông tin đã học từ Train để chuẩn hóa Test
X_test_scaled = scaler.transform(X_test)


# tạo mô hình logistic regression
model = LogisticRegression(max_iter=1000, random_state=42)

# huấn luyện mô hình
model.fit(X_train_scaled, y_train)

print("\n===== HUẤN LUYỆN MÔ HÌNH HOÀN TẤT =====")

# dự đoán trên tập test
y_pred = model.predict(X_test_scaled)

print("\n===== GIÁ TRỊ THỰC TẾ =====")
print(y_test)

print("\n===== GIÁ TRỊ DỰ ĐOÁN =====")
print(y_pred)

# đánh giá mô hình bằng các chỉ số Accuracy, Precision, Recall và F1-score
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred, average="weighted")

recall = recall_score(y_test, y_pred, average="weighted")

f1 = f1_score(y_test, y_pred, average="weighted")


print("\n===== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH =====")

print("Accuracy :", accuracy)

print("Precision:", precision)

print("Recall   :", recall)

print("F1-score :", f1)

# Classification report
print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)


print("\n===== CONFUSION MATRIX =====")

print(cm)


# Vẽ confusion matrix

plt.figure(figsize=(7, 5))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.xticks(range(3), iris.target_names)

plt.yticks(range(3), iris.target_names)


# Ghi số lượng vào từng ô

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(j, i, cm[i, j], ha="center", va="center")


plt.colorbar()

plt.tight_layout()

plt.show()

# Tinh chỉnh mô hình bằng GridSearchCV

param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "solver": ["lbfgs"],
    "max_iter": [500, 1000],
}

grid_search = GridSearchCV(
    LogisticRegression(random_state=42), param_grid, cv=5, scoring="accuracy"
)

# Huấn luyện mô hình với các tham số khác nhau và tìm ra mô hình tốt nhất

grid_search.fit(X_train_scaled, y_train)


# In ra tham số tốt nhất và độ chính xác tương ứng
print("\n===== THAM SỐ TỐT NHẤT =====")

print(grid_search.best_params_)


print("\n===== ĐỘ CHÍNH XÁC TỐT NHẤT KHI CROSS VALIDATION =====")

print(grid_search.best_score_)

# Lấy mô hình tốt nhất từ GridSearchCV
best_model = grid_search.best_estimator_


# Dự đoán trên tập test với mô hình tốt nhất
best_y_pred = best_model.predict(X_test_scaled)


# Đánh giá mô hình tốt nhất bằng các chỉ số Accuracy, Precision, Recall và F1-score
best_accuracy = accuracy_score(y_test, best_y_pred)


print("\n===== ACCURACY CỦA MÔ HÌNH TỐT NHẤT =====")

print(best_accuracy)


print("\n===== CLASSIFICATION REPORT CỦA MÔ HÌNH TỐT NHẤT =====")

print(classification_report(y_test, best_y_pred, target_names=iris.target_names))


# Confusion matrix của mô hình tốt nhất

result = pd.DataFrame({"Actual": y_test, "Predicted": best_y_pred})


# In ra kết quả dự đoán chi tiết

result["Actual Species"] = result["Actual"].apply(lambda x: iris.target_names[x])


result["Predicted Species"] = result["Predicted"].apply(lambda x: iris.target_names[x])


print("\n===== KẾT QUẢ DỰ ĐOÁN CHI TIẾT =====")

print(result)


# Dữ liệu cho bông hoa mới
new_flower = [
    [5.1, 3.5, 1.4, 0.2]  # Sepal Length  # Sepal Width  # Petal Length  # Petal Width
]


# Chuẩn hóa bông hoa mới

new_flower_scaled = scaler.transform(new_flower)


# Dự đoán

prediction = best_model.predict(new_flower_scaled)


# Hien thị kết quả dự đoán
predicted_species = iris.target_names[prediction[0]]


print("\n===== DỰ ĐOÁN BÔNG HOA MỚI =====")

print("Thông số bông hoa:")

print(new_flower)


print("Loài hoa dự đoán:")

print(predicted_species)
