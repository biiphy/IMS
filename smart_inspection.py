import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os

# ============== Configuration ==============
# 請將這裡的路徑替換為您下載的數據集主目錄
DATA_PATH = '/Users/biphykuo/Desktop/IMSpaper/datasets' 
IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 20 # 為了演示，設置較少的 Epochs，實際訓練需更多
MODEL_FILENAME = 'smart_inspection_model.h5'

# ============== Data Preprocessing ==============

def prepare_data(data_dir):
    """根據論文方法，準備數據集和圖像增強。"""
    print("--- 準備數據集和圖像增強 ---")
    
    # 應用圖像增強和正規化 (論文中常見的處理方法)
    datagen = ImageDataGenerator(
        rescale=1./255, 
        rotation_range=20,
        horizontal_flip=True,
        validation_split=0.2 # 劃分訓練集和驗證集
    )

    # 獲取訓練集
    train_generator = datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary', # 二元分類 (有缺陷/無缺陷)
        subset='training'
    )
    
    # 獲取驗證集
    validation_generator = datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation'
    )
    
    return train_generator, validation_generator

# ============== Model Definition & Training ==============

def create_custom_cnn(input_shape):
    """
    根據論文的 Custom CNN 結構 (多個卷積層後接全連接層) 建立模型。
    這是實現高準確率的關鍵步驟。
    """
    print("--- 建立CustomCNN模型架構 ---")
    
    model = Sequential([
        # 卷積層 1
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),

        # 卷積層 2
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # 卷積層 3 (增加深度以提高特徵提取能力)
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # 展平層
        Flatten(),
        
        # 全連接層 (Dense Layer)
        Dense(512, activation='relu'),
        Dropout(0.5), 
        
        # 輸出層: 二元分類 (有缺陷 vs. 無缺陷)
        Dense(1, activation='sigmoid') # Sigmoid 輸出機率
    ])
    
    # 編譯模型：使用二元交叉熵和 Adam 優化器
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()
    return model

def train_and_save_model(train_gen, valid_gen):
    """訓練模型並儲存權重。"""
    model = create_custom_cnn(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    
    print(f"\n--- 開始訓練模型 ---")
    model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=valid_gen
    )
    
    model.save(MODEL_FILENAME)
    print(f"\n--- 模型訓練完成並儲存到 {MODEL_FILENAME} ---")
    return model

# ============== Shop Floor Application Simulation ==============

def predict_new_image(model_file_path, image_path):
    """
    模擬 Shop Floor 應用程式的功能：載入圖像，預測並顯示結果。
    這是最終的軟體演示環節。
    """
    if not os.path.exists(model_file_path):
        print(f"錯誤：找不到模型文件 {model_file_path}。請先運行訓練。")
        return

    print("\n--- 模擬實時品管檢測 ---")
    
    try:
        model = load_model(model_file_path)
    except:
        print("錯誤：模型加載失敗。")
        return

    try:
        # 圖像加載和預處理
        img = Image.open(image_path).convert('RGB').resize(IMAGE_SIZE)
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
    except FileNotFoundError:
        print(f"錯誤：找不到測試圖像 {image_path}。請確保路徑正確。")
        return
    except Exception as e:
        print(f"圖像處理錯誤: {e}")
        return

    # 進行預測
    prediction = model.predict(img_array)[0]
    confidence = prediction[0]
    
    # 判斷結果 (分類標籤 [0] Normal, [1] Defective)
    # 由於數據生成器預設 'defective' (有缺陷) 是 0, 'normal' 是 1，但為了直觀，我們反轉解讀
    if confidence < 0.5:
        result = "REJECT: DEFECT DETECTED"
        label = "Defective"
    else:
        result = "ACCEPT: PRODUCT IS NORMAL"
        label = "Normal"
        
    print(f"--- 檢測結果 ---")
    print(f"預測標籤: {label}")
    print(f"缺陷/正常信心分數 (0.0:Defective, 1.0:Normal): {confidence:.4f}")
    print(f"品管決策: {result}")

# ==============Main Execution==============

test_image_path = os.path.join(DATA_PATH, 'test', 'defective', 'cast_def_0_61.jpeg') 

if __name__ == "__main__":
    if not os.path.exists(MODEL_FILENAME):
        print("\n--- 檢測到模型不存在，啟動訓練模式 ---")
        # --- 訓練階段 (只在模型不存在時運行) ---
        train_gen, valid_gen = prepare_data(DATA_PATH)
        trained_model = train_and_save_model(train_gen, valid_gen)
        
        # 訓練完成後，立即進行一次測試
        if os.path.exists(test_image_path):
             predict_new_image(MODEL_FILENAME, test_image_path)
    else:
        print("\n--- 檢測到模型已存在，啟動測試模式 ---")
        # --- 測試階段 (只在模型已存在時運行) ---
        if os.path.exists(test_image_path):
             predict_new_image(MODEL_FILENAME, test_image_path)
        else:
             print(f"錯誤：找不到測試圖像 {test_image_path}，請檢查路徑。")
