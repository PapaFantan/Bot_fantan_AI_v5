from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# ✅ Dữ liệu mẫu (anh có thể thay bằng dữ liệu thật)
history = [1, 2, 3, 4, 2, 1, 3, 4, 1, 2, 3, 1, 4, 2, 3, 1, 2, 4, 3, 1]

# ✅ Tạo tập huấn luyện từ 5 số liên tiếp
X = []
y = []
for i in range(len(history) - 5):
    X.append(history[i:i+5])
    y.append(history[i+5])

# ✅ Huấn luyện model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# ✅ Tạo thư mục nếu chưa có
save_path = "D:/BOT AI/BOT FANTAN V5.0"
os.makedirs(save_path, exist_ok=True)

# ✅ Lưu model vào file .pkl
joblib.dump(model, os.path.join(save_path, "fantan_model_v5.pkl"))
print("✅ Model đã được huấn luyện và lưu thành công!")