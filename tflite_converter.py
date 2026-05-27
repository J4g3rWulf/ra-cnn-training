import tensorflow as tf

try:
    model = tf.keras.models.load_model('trash_classifier_model_finetuned.keras')

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Float16: reduz o modelo ~50% mantendo precisão próxima ao original
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()

    output_path = 'trash_classifier_model_optimized.tflite'
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"Modelo convertido com sucesso: {output_path}")
    print(f"Tamanho: {size_mb:.2f} MB")

except (OSError, FileNotFoundError):
    print("Erro: arquivo 'trash_classifier_model_finetuned.keras' nao encontrado.")
except Exception as e:
    print(f"Erro inesperado durante a conversao: {e}")