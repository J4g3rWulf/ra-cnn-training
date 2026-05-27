import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import json

# Threads
tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(4)

# Configuração
IMAGE_SIZE    = (256, 256)
BATCH_SIZE    = 24
EPOCHS_PHASE1 = 30    # Backbone congelado - aprende só o classificador
EPOCHS_PHASE2 = 20    # Fine-tuning - ajuste fino do backbone
DATA_DIR      = './images/train'
VALIDATION_SPLIT_CF = 0.1
FINE_TUNE_AT  = 200   # Congelar camadas 0..199, descongelar 200 em diante

# ─── Focal Loss ───────────────────────────────────────────────────────────────
def focal_loss_multiclass(y_true, y_pred, alpha=0.25, gamma=3.0):
    num_classes   = tf.shape(y_pred)[-1]
    y_true_onehot = tf.one_hot(tf.cast(y_true, tf.int32), depth=num_classes)
    epsilon       = tf.keras.backend.epsilon()
    y_pred        = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
    pt            = tf.reduce_sum(y_true_onehot * y_pred, axis=-1)
    mod_factor    = tf.pow(1. - pt, gamma)
    ce            = -tf.math.log(pt)
    alpha_factor  = alpha if isinstance(alpha, (float, int)) else \
                    tf.reduce_sum(y_true_onehot * alpha, axis=-1)
    return tf.reduce_mean(alpha_factor * mod_factor * ce)

# ─── Dataset ──────────────────────────────────────────────────────────────────
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR, validation_split=VALIDATION_SPLIT_CF,
    subset="training", seed=123,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR, validation_split=VALIDATION_SPLIT_CF,
    subset="validation", seed=123,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
AUTOTUNE    = tf.data.AUTOTUNE

train_ds = (train_ds.cache().shuffle(1000)
            .map(lambda x, y: (x, y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))
val_ds   = (val_ds.cache()
            .map(lambda x, y: (x, y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))

# ─── Data Augmentation ────────────────────────────────────────────────────────
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
    layers.GaussianNoise(0.05)
], name="data_augmentation")

# ─── Backbone ─────────────────────────────────────────────────────────────────
# include_preprocessing=True: aceita pixels [0,255] - sem mudanças no app Android
# weights='imagenet': pesos pré-treinados em 14M de imagens
base_model = tf.keras.applications.EfficientNetV2B0(
    include_top=False,
    weights='imagenet',
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_preprocessing=True
)
base_model.trainable = False  # Fase 1: backbone congelado

# ─── Modelo (Functional API) ──────────────────────────────────────────────────
inputs  = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
x       = data_augmentation(inputs)
x       = base_model(x, training=False)  # training=False mantém BN do ImageNet
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.Dense(256, activation='relu',
                        kernel_regularizer=regularizers.l2(1e-4))(x)
x       = layers.Dropout(0.4)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)
model   = tf.keras.Model(inputs, outputs)

# ─── Callbacks ────────────────────────────────────────────────────────────────
checkpoint = ModelCheckpoint(
    filepath='checkpoints/efficientnet_epoch_{epoch:02d}_val{val_accuracy:.2f}.keras',
    monitor='val_accuracy', save_best_only=True, verbose=1
)

# ─── Fase 1: treinar só o classificador ───────────────────────────────────────
print("\n=== Fase 1: Backbone congelado ===")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=focal_loss_multiclass,
    metrics=['accuracy']
)
model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_PHASE1,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                          min_lr=1e-6, verbose=1),
        checkpoint
    ]
)

# ─── Fase 2: fine-tuning parcial do backbone ──────────────────────────────────
print(f"\n=== Fase 2: Fine-tuning (camadas {FINE_TUNE_AT}+) ===")
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

# LR muito baixo para não destruir os pesos do ImageNet
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=focal_loss_multiclass,
    metrics=['accuracy']
)
model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_PHASE2,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2,
                          min_lr=1e-7, verbose=1),
        checkpoint
    ]
)

# ─── Salvar ───────────────────────────────────────────────────────────────────
model.save('trash_classifier_model_efficientnet.keras')

with open('class_names.json', 'w') as f:
    json.dump(class_names, f, indent=2)
print(f"Classes salvas: {class_names}")