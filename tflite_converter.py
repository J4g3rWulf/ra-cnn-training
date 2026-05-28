import tensorflow as tf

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

try:
    model = tf.keras.models.load_model(
        'trash_classifier_model_efficientnet.keras',
        compile=False,
        custom_objects={'focal_loss_multiclass': focal_loss_multiclass}
    )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Float16: reduz o modelo ~50% mantendo precisão próxima ao original
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()

    output_path = 'model_efficientnet_v2.tflite' # Mudar a versão se for converter um novo modelo
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"Modelo convertido com sucesso: {output_path}")
    print(f"Tamanho: {size_mb:.2f} MB")

except (OSError, FileNotFoundError):
    print("Erro: arquivo .keras nao encontrado.")
except Exception as e:
    print(f"Erro inesperado durante a conversao: {e}")