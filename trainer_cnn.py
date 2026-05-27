# trainer_cnn.py
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import json

# Número de threads usadas dentro de uma operação individual (como multiplicação de matrizes)
tf.config.threading.set_intra_op_parallelism_threads(8)

# Número de threads usadas entre operações independentes
tf.config.threading.set_inter_op_parallelism_threads(4)

# Configuração
IMAGE_SIZE = (256, 256)                     # Dimensões da imagem de entrada (altura, largura)
BATCH_SIZE = 24                             # Número de imagens processadas por passo de treinamento
EPOCHS_INITIAL = 70                         # Épocas para a fase inicial de treinamento
EPOCHS_FINE_TUNE = 35                       # Épocas para o ajuste fino com taxa de aprendizado menor
DATA_DIR = './images/train'                 # Caminho para as pastas de imagens de treinamento
VALIDATION_SPLIT_CF = 0.1                   # 10% dos dados usados para validação

def focal_loss_multiclass(y_true, y_pred, alpha=0.25, gamma=3.0):

    num_classes = tf.shape(y_pred)[-1]
    y_true_onehot = tf.one_hot(tf.cast(y_true, tf.int32),
                               depth=num_classes)

    epsilon = tf.keras.backend.epsilon()
    y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

    pt = tf.reduce_sum(y_true_onehot * y_pred, axis=-1)
    modulating_factor = tf.pow(1. - pt, gamma)
    ce = -tf.math.log(pt)

    if isinstance(alpha, (float, int)):
        alpha_factor = alpha
    else:
        alpha_factor = tf.reduce_sum(y_true_onehot * alpha, axis=-1)

    loss = alpha_factor * modulating_factor * ce
    return tf.reduce_mean(loss)

# Carregamento e pré-processamento do dataset
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=VALIDATION_SPLIT_CF,
    subset="training",           # Subconjunto de treinamento
    seed=123,                    # Semente para reprodutibilidade
    image_size=IMAGE_SIZE,       # Redimensionar imagens para o tamanho de entrada do modelo
    batch_size=BATCH_SIZE        # Tamanho do lote
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=VALIDATION_SPLIT_CF,
    subset="validation",         # Subconjunto de validação
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names                      # Lista de rótulos de classes
AUTOTUNE = tf.data.AUTOTUNE                             # Ajuste automático de desempenho para o pipeline de dados

# Pipeline de treinamento com mapeamento multi-thread
train_ds = train_ds.cache()                             # Cache dos dados em memória para evitar recarregamento a cada época
train_ds = train_ds.shuffle(1000)                       # Embaralhar dados de treinamento para melhor generalização
train_ds = train_ds.map(lambda x, y: (x, y),           # Mapeamento identidade (placeholder para pré-processamento)
                        num_parallel_calls=AUTOTUNE)    # Usar múltiplas threads automaticamente
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)      # Sobrepor pré-processamento e execução do modelo para desempenho

# Pipeline de validação com mapeamento multi-thread
val_ds = val_ds.cache()                                 # Cache dos dados de validação em memória
val_ds = val_ds.map(lambda x, y: (x, y),               # Mapeamento identidade (placeholder para pré-processamento)
                    num_parallel_calls=AUTOTUNE)        # Chamadas paralelas multi-thread
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)          # Prefetch para carregamento eficiente

# Aumento de dados (aplicado apenas durante o treinamento)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),  # Inverte a imagem horizontalmente e verticalmente
    layers.RandomRotation(0.2),                    # Rotaciona a imagem em até 20% da volta completa
    layers.RandomTranslation(0.1, 0.1),            # Desloca a imagem em até 10% nos eixos X e Y
    layers.RandomZoom(0.2),                        # Altera o zoom em até 20%
    layers.RandomContrast(0.2),                    # Altera o contraste em até 20%
    layers.RandomBrightness(0.2),                  # Altera o brilho em até 20%
    layers.GaussianNoise(0.05)                     # Adiciona ruído gaussiano para simular imperfeições da câmera
])

# Modelo CNN personalizado
# Nota: BatchNormalization é aplicado apenas no primeiro bloco convolucional.
# Em datasets pequenos (~100 imagens por classe), BN em todas as camadas aumenta
# a capacidade do modelo além do que os dados suportam, causando colapso de classe.
model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),  # Normalizar valores de pixels

    layers.Conv2D(32, (3, 3), activation='relu'),           # Primeira camada convolucional
    layers.BatchNormalization(),                            # Normalização das ativações
    layers.MaxPooling2D(2, 2),                              # Redução de dimensionalidade

    layers.Conv2D(64, (3, 3), activation='relu'),           # Segunda camada convolucional
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),          # Terceira camada convolucional
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(256, (3, 3), activation='relu'),          # Quarta camada convolucional
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(512, (3, 3), activation='relu'),          # Quinta camada convolucional
    layers.MaxPooling2D(2, 2),

    layers.GlobalAveragePooling2D(),                        # Pooling global em vez de achatar

    layers.Dense(512, activation='relu',
                 kernel_regularizer=regularizers.l2(1e-4)), # Camada totalmente conectada com regularização L2
    layers.Dropout(0.4),                                    # Desliga 40% dos neurônios aleatoriamente para evitar overfitting

    layers.Dense(len(class_names), activation='softmax')    # Camada de saída com probabilidades por classe
])

# Ajuste dinâmico da taxa de aprendizado para o treino inicial
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',   # Monitora a perda de validação
    factor=0.5,           # Reduz a taxa de aprendizado em 50% ao estagnar
    patience=3,           # Aguarda 3 épocas sem melhora antes de reduzir
    min_lr=1e-6,          # Taxa de aprendizado mínima permitida
    verbose=1             # Exibe mensagem ao reduzir
)

# EarlyStopping para o treino inicial
early_stop_initial = EarlyStopping(
    monitor='val_loss',           # Monitora a perda de validação
    patience=10,                  # Para após 10 épocas sem melhora
    restore_best_weights=True     # Restaura os melhores pesos ao encerrar
)

# Salva o melhor modelo a cada época para evitar perda de progresso
checkpoint = ModelCheckpoint(
    filepath='checkpoints/cnn_epoch_{epoch:02d}_val{val_accuracy:.2f}.keras',
    monitor='val_accuracy',       # Salva apenas quando val_accuracy melhorar
    save_best_only=True,
    verbose=1
)

# Ajuste dinâmico da taxa de aprendizado para o treino secundário
reduce_lr_secondary = ReduceLROnPlateau(
    monitor='val_loss',   # Monitora a perda de validação
    factor=0.3,           # Redução mais agressiva: 30% do valor atual
    patience=2,           # Menos paciência para reação mais rápida
    min_lr=1e-7,          # Taxa mínima ainda menor para ajuste fino
    verbose=1
)

# EarlyStopping para o treino secundário
early_stop_secondary = EarlyStopping(
    monitor='val_loss',           # Monitora a perda de validação
    patience=5,                   # Menos paciência — foco em ajuste fino
    restore_best_weights=True     # Restaura os melhores pesos ao encerrar
)

# ─── Fase 1: Treino inicial ───────────────────────────────────────────────────
print("\n=== Fase 1: Treino inicial ===")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),  # Taxa inicial reduzida para evitar overfitting precoce
    loss=focal_loss_multiclass,                               # Perda focal para lidar com desbalanceamento de classes
    metrics=['accuracy']
)

model.fit(
    train_ds,                                    # Dataset de treinamento
    validation_data=val_ds,                      # Dataset de validação
    epochs=EPOCHS_INITIAL,                       # Número máximo de épocas
    callbacks=[early_stop_initial,               # Interrupção antecipada
               reduce_lr,                        # Ajuste dinâmico do LR
               checkpoint]                       # Salvamento do melhor modelo
)

# ─── Fase 2: Treino secundário ────────────────────────────────────────────────
print("\n=== Fase 2: Treino secundário ===")
current_lr = float(model.optimizer.learning_rate.numpy())  # Captura o LR atual ao fim da fase 1

model.compile(
    optimizer=tf.keras.optimizers.Adam(current_lr),  # Continua do LR onde a fase 1 parou
    loss=focal_loss_multiclass,
    metrics=['accuracy']
)

model.fit(
    train_ds,                        # Dataset de treinamento
    validation_data=val_ds,          # Dataset de validação
    epochs=EPOCHS_FINE_TUNE,         # Número máximo de épocas do ajuste fino
    callbacks=[early_stop_secondary, # Interrupção antecipada mais restritiva
               reduce_lr_secondary,  # Ajuste de LR mais agressivo
               checkpoint]           # Salvamento do melhor modelo
)

# ─── Salvar ───────────────────────────────────────────────────────────────────
model.save('trash_classifier_model_cnn.keras')

# Salvar mapeamento de classes para garantir consistência com o app
with open('class_names.json', 'w') as f:
    json.dump(class_names, f, indent=2)
print(f"Classes salvas: {class_names}")