# 🧠 Rede Neural — Classificador de Lixo Reciclável

> Este repositório contém os códigos de **treinamento, avaliação e conversão** da rede neural usada no aplicativo **RecycleApp**.

> O objetivo do modelo é **classificar imagens de resíduos** em 10 categorias específicas (ex.: garrafa de vidro, copo plástico, papel amassado, etc.), mapeadas para 4 superclasses de reciclagem (Vidro, Plástico, Papel, Metal), gerando um **arquivo `.tflite` otimizado para rodar localmente no Android**, sem necessidade de internet.

> O código-fonte do aplicativo Android que integra este modelo está disponível em:
> 👉 [Repositório do RecycleApp](https://github.com/J4g3rWulf/automatic-happiness)

---

## 📈 Evolução do modelo

Este repositório documenta a evolução do classificador ao longo de duas fases distintas:

### Fase 1 — TCC (CNN Customizada)

Durante o desenvolvimento do TCC, foi implementada uma **CNN customizada treinada do zero**, com 5 blocos convolucionais e focal loss multiclasse para lidar com o desbalanceamento de classes. O modelo atingiu **74% de F1-score** no conjunto de teste, resultado considerado satisfatório dado o tamanho reduzido do dataset (~1.000 imagens).

### Fase 2 — Pós-TCC (Transfer Learning com EfficientNetV2B0)

Após a entrega e aprovação do TCC, o projeto foi aprimorado voluntariamente com uma abordagem de **transfer learning** utilizando o backbone **EfficientNetV2B0**, pré-treinado no ImageNet. Em vez de aprender a reconhecer padrões visuais do zero, o modelo parte de um backbone que já domina extração de texturas, formas e reflexos - características fundamentais para distinguir vidro de plástico ou papel de papelão.

O resultado foi um salto de **74% para 96% de F1-score**, com 6 das 10 classes atingindo 100% de acurácia no teste.

| Modelo     | Abordagem                               | F1-score |
| ---------- | --------------------------------------- | -------- |
| TCC        | CNN customizada do zero                 | 74%      |
| Pós-TCC v1 | EfficientNetV2B0 + transfer learning    | 93%      |
| Pós-TCC v2 | EfficientNetV2B0 + focal loss ponderada | **96%**  |

Ambas as abordagens estão documentadas e disponíveis neste repositório para fins comparativos.

---

## ⚙️ Tecnologias utilizadas

- **Linguagem:** Python 3.13+
- **Deep Learning:** TensorFlow 2.21 / Keras
- **Backbone:** EfficientNetV2B0 (pré-treinado no ImageNet)
- **Pré-processamento de imagens:** Pillow (PIL)
- **Métricas e avaliação:** scikit-learn
- **Visualização:** Matplotlib + Seaborn
- **Outros:**
  - Camadas de aumento de dados (data augmentation) do Keras
  - Callbacks de treinamento (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`)
  - Conversão para TensorFlow Lite com quantização Float16

---

## 🧱 Estrutura do projeto

```text
recycle-model-test/
├─ images/
│  ├─ train/                # Conjunto de treino + validação (subpastas por classe)
│  │  ├─ glass_bottle/
│  │  ├─ glass_cup/
│  │  ├─ metal_can/
│  │  ├─ paper_bag/
│  │  ├─ paper_ball/
│  │  ├─ paper_milk_package/
│  │  ├─ paper_package/
│  │  ├─ plastic_bottle/
│  │  ├─ plastic_cup/
│  │  └─ plastic_transparent_cup/
│  └─ test/                 # Conjunto de teste (mesmos nomes de pastas/classes)
│
├─ trainer_efficientnet.py  # ⭐ Treinamento principal — EfficientNetV2B0 (96% F1)
├─ trainer_cnn.py           # Treinamento alternativo — CNN customizada (abordagem do TCC)
├─ evaluate.py              # Avaliação em conjunto de teste + matriz de confusão
├─ resize_images.py         # Utilitário para padronizar tamanho das imagens
├─ tflite_converter.py      # Conversão do modelo Keras para TFLite (Float16)
├─ class_names.json         # Mapeamento de índices para nomes de classes (gerado pelo treino)
├─ model_efficientnet_v2.tflite  # ⭐ Modelo oficial em uso no app (96% F1)
├─ model_efficientnet_v1.tflite  # Versão anterior (93% F1, histórico)
├─ requirements.txt         # Dependências do projeto
└─ .gitignore
```

> Os modelos `.keras` não são versionados por serem arquivos grandes (gerados localmente pelo treino).

---

## 🧪 Pipeline do modelo

A pipeline é dividida em 4 etapas:

1. Preparação do dataset
2. Treinamento (CNN customizada ou EfficientNetV2B0)
3. Avaliação em conjunto de teste
4. Conversão para TensorFlow Lite

---

### 1️⃣ Preparação do dataset

O TensorFlow usa `image_dataset_from_directory`, que espera:

```text
images/
├─ train/
│  ├─ classe_1/
│  ├─ classe_2/
│  └─ ...
└─ test/
   ├─ classe_1/
   └─ ...
```

#### 🔧 Padronização do tamanho das imagens

O script `resize_images.py` padroniza as imagens sem sobrescrever os originais:

1. Abre todas as imagens da pasta `images/train`
2. Corrige rotação com base no EXIF
3. Converte para RGB
4. Redimensiona mantendo proporção (`thumbnail`)
5. Aplica padding cinza neutro para tamanho fixo (`TARGET_SIZE`)
6. Salva em `images/train_resized/` (não destrutivo)

```python
DATA_DIR   = "./images/train"
OUTPUT_DIR = "./images/train_resized"
TARGET_SIZE = (256, 256)  # Compatível com IMAGE_SIZE do trainer
```

---

### 2️⃣a Treinamento — EfficientNetV2B0 (`trainer_efficientnet.py`) ⭐

#### Por que EfficientNetV2B0?

Uma CNN treinada do zero precisa aprender a reconhecer bordas, texturas e formas a partir de ~1.000 imagens - uma tarefa difícil com dados tão limitados. O EfficientNetV2B0 foi pré-treinado pelo Google no ImageNet com 14 milhões de imagens e já domina essas habilidades visuais. O treino apenas ensina ao backbone quais são as 10 classes específicas do projeto.

#### 2 fases de treinamento

**Fase 1 — Backbone congelado:**
O backbone permanece fixo. Apenas o classificador final (Dense + Dropout + Softmax) aprende. LR alto (`1e-3`) porque só poucos parâmetros mudam.

**Fase 2 — Fine-tuning conservador:**
As últimas camadas do backbone são descongeladas (`FINE_TUNE_AT = 300`). LR muito baixo (`1e-5`) para não degradar os pesos aprendidos na fase 1.

```python
# Backbone pré-treinado
base_model = tf.keras.applications.EfficientNetV2B0(
    include_top=False,
    weights='imagenet',
    input_shape=(256, 256, 3),
    include_preprocessing=True   # aceita pixels [0,255] — sem mudanças no app Android
)
```

#### Focal Loss com pesos por classe

Em vez de alpha escalar fixo, os pesos são calculados automaticamente pelo dataset real, dando mais importância às classes com menos imagens:

```python
from sklearn.utils.class_weight import compute_class_weight

all_labels = np.concatenate([y.numpy() for _, y in train_ds])
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(len(class_names)),
    y=all_labels
)
alpha_weights = (class_weights_array / class_weights_array.sum()).tolist()
```

#### Data augmentation

```python
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),      # Só horizontal - objetos não aparecem invertidos
    layers.RandomRotation(0.2),           # ±72° cobre objetos inclinados/tombados
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
    layers.GaussianNoise(0.05)
])
```

---

### 2️⃣b Treinamento alternativo — CNN Customizada (`trainer_cnn.py`)

Abordagem original desenvolvida no TCC. CNN de 5 blocos convolucionais treinada do zero com focal loss e duas fases de treino. Mantida no repositório para fins comparativos e documentação da evolução do projeto.

```python
model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255, input_shape=(256, 256, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    # ... 4 blocos adicionais
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.4),
    layers.Dense(len(class_names), activation='softmax')
])
```

---

### 3️⃣ Avaliação do modelo (`evaluate.py`)

Carrega o modelo e o conjunto de teste e calcula:

- Acurácia e log loss por classe
- Acurácia, precisão, recall e F1-score globais
- Matriz de confusão (visualizada via Seaborn)

```python
model = tf.keras.models.load_model(
    'trash_classifier_model_efficientnet.keras',
    compile=False,
    custom_objects={'focal_loss_multiclass': focal_loss_multiclass}
)
```

#### Resultados do modelo EfficientNetV2B0 v2

| Classe                  | Acurácia |
| ----------------------- | -------- |
| glass_bottle            | 90%      |
| glass_cup               | 90%      |
| metal_can               | 100%     |
| paper_bag               | 100%     |
| paper_ball              | 100%     |
| paper_milk_package      | 100%     |
| paper_package           | 100%     |
| plastic_bottle          | 90%      |
| plastic_cup             | 100%     |
| plastic_transparent_cup | 90%      |
| **F1-score geral**      | **96%**  |

Os 4 erros restantes ocorrem entre materiais transparentes (vidro vs. plástico), o que representa o limite natural do dataset atual.

---

### 4️⃣ Conversão para TensorFlow Lite (`tflite_converter.py`)

O modelo é convertido com **quantização Float16**, que reduz o tamanho em ~50% mantendo precisão próxima ao original:

```python
model = tf.keras.models.load_model(
    'trash_classifier_model_efficientnet.keras',
    compile=False,
    custom_objects={'focal_loss_multiclass': focal_loss_multiclass}
)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()

with open('model_efficientnet_v2.tflite', 'wb') as f:
    f.write(tflite_model)
```

O `custom_objects` é necessário porque o modelo foi salvo com a função de perda customizada e precisa dela para deserialização.

---

## ▶️ Como reproduzir localmente

### 1. Clonar o repositório

```bash
git clone https://github.com/GianlucaPaz/solid-dollop.git
cd solid-dollop
```

### 2. Criar e ativar ambiente virtual

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Organizar o dataset

Colocar as imagens em:

- `images/train/<nome_da_classe>/` — treino e validação
- `images/test/<nome_da_classe>/` — teste final (imagens que o modelo nunca viu)

Os nomes das subpastas em `train/` e `test/` devem ser idênticos.

### 5. (Opcional) Padronizar tamanho das imagens

```bash
python resize_images.py
```

### 6. Treinar o modelo

```bash
# Abordagem principal — EfficientNetV2B0 (recomendada)
python trainer_efficientnet.py

# Abordagem alternativa — CNN customizada (referência do TCC)
python trainer_cnn.py
```

Ao final do treino são gerados:

- `trash_classifier_model_efficientnet.keras` (ou `_cnn.keras`)
- `class_names.json` — mapeamento de índices para nomes de classes

### 7. Avaliar em conjunto de teste

```bash
python evaluate.py
```

### 8. Gerar modelo TFLite

```bash
python tflite_converter.py
```

Saída: `model_efficientnet_v2.tflite` — arquivo usado pelo app Android.

---

## 🔗 Integração com o RecycleApp

O arquivo `model_efficientnet_v2.tflite` é copiado para a pasta `assets/` do app Android. A classe `TrashClassifier.kt` faz:

1. Carregamento da imagem a partir de uma URI
2. Redimensionamento para 256×256
3. Conversão para `ByteBuffer` float32 com valores `[0–255]` (o pré-processamento é interno ao modelo via `include_preprocessing=True`)
4. Execução do modelo TFLite com `CONFIDENCE_THRESHOLD = 0.65`
5. Mapeamento do índice de classe para o material exibido na interface (Vidro, Papel, Plástico, Metal ou Indefinido)

---

## 👥 Equipe

Projeto desenvolvido como parte do TCC do curso de Ciência da Computação — Universidade Veiga de Almeida, integrado ao aplicativo móvel RecycleApp. Melhorias pós-TCC realizadas voluntariamente.

- **Davi Millan Alves**
- **Gabriel Mesquita Gusmão**
- **Gianluca do Nascimento Paz**
