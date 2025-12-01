import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Configuration ---
DATASET_PATH = 'data/train' # IMPORTANT: Change this path if your data is elsewhere
MODEL_FILE = 'waste_segregation_model.h5'
IMG_WIDTH, IMG_HEIGHT = 150, 150
BATCH_SIZE = 16
EPOCHS = 20 # Start with a low number for testing, increase for better accuracy

if not os.path.isdir(DATASET_PATH):
    print(f"ERROR: Dataset path not found at '{DATASET_PATH}'. Please create the 'data/train' folder and add category sub-folders (Plastic, Metal, Paper, Organic) with images inside.")
    exit()

def build_and_train_model():
    print("--- Starting Data Loading and Preprocessing ---")
    
    # Data Augmentation and Scaling
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2) # 20% for validation

    # Load Data
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training')

    validation_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation')

    num_classes = train_generator.num_classes
    print(f"Detected {num_classes} classes.")

    print("--- Building CNN Model ---")
    # Simple CNN Architecture
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()

    print("--- Training Model ---")
    model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE)

    # Save the model
    model.save(MODEL_FILE)
    print(f"\nModel training complete and saved as {MODEL_FILE}")

if __name__ == '__main__':
    build_and_train_model()