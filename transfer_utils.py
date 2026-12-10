import keras
from keras import layers
import tensorflow as tf
import matplotlib.pyplot as plt

def build_model(arch, dropout, image_size, num_classes):
    shape = (image_size, image_size, 3)

    if arch == "convnext":
        base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet", input_shape=shape)
        prep = layers.Identity()
    elif arch == "resnet50":
        base = keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=shape)
        prep = layers.Lambda(keras.applications.resnet50.preprocess_input)
    elif arch == "efficientnet":
        base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=shape)
        prep = layers.Identity()
    else:
        raise ValueError(arch)

    inputs = keras.Input(shape)
    x = prep(inputs)
    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    return keras.Model(inputs, outputs), base

class MacroF1(keras.metrics.Metric):
    """Macro-averaged F1, accumulated through a confusion matrix. Accepts one-hot or integer labels."""

    def __init__(self, num_classes, name="macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.cm = self.add_weight(
            name="confusion_matrix", shape=(num_classes, num_classes), initializer="zeros"
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        if len(y_true.shape) > 1 and y_true.shape[-1] == self.num_classes:
            y_true = keras.ops.argmax(y_true, axis=-1)
        y_true = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
        y_pred = keras.ops.argmax(y_pred, axis=-1)

        indices = y_true * self.num_classes + y_pred
        cm = keras.ops.reshape(
            keras.ops.bincount(indices, minlength=self.num_classes ** 2),
            (self.num_classes, self.num_classes),
        )
        self.cm.assign_add(keras.ops.cast(cm, self.dtype))

    def result(self):
        tp = keras.ops.diag(self.cm)
        fp = keras.ops.sum(self.cm, axis=0) - tp
        fn = keras.ops.sum(self.cm, axis=1) - tp

        eps = keras.backend.epsilon()
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        return keras.ops.mean(f1)

    def reset_state(self):
        self.cm.assign(keras.ops.zeros_like(self.cm))


def make_metrics(num_classes):
    return [
        MacroF1(num_classes),
        keras.metrics.SparseTopKCategoricalAccuracy(5, name="top5"),
    ]


def make_loss():
    return keras.losses.SparseCategoricalCrossentropy()


def plot_history(history, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, label in [(axes[0], "macro_f1", "Macro-F1"), (axes[1], "loss", "Loss")]:
        ax.plot(history[key], label=f"Training {label}")
        ax.plot(history[f"val_{key}"], label=f"Validation {label}")
        ax.set_title(f"{title} - {label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()

def make_tf_dataset(dataframe, training, class_weights, batch, image_size):

    paths = dataframe['path'].values
    ids = dataframe['encoded_id'].values.astype('int32')

    dataset = tf.data.Dataset.from_tensor_slices((paths, ids))

    if training:
        dataset = dataset.shuffle(len(dataframe), seed = 42, reshuffle_each_iteration = True)

    def _map(path, id): # the _ symbolises an internal function
        x = load_image(path, image_size)

        if training:
            return x, id, tf.gather(class_weights, id)
        return x, id

    return dataset.map(_map, num_parallel_calls = tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)

def load_image(path, image_size):

    image = tf.io.decode_jpeg(tf.io.read_file(path), channels = 3) # since we have RBG images, there are 3 channels
    image = tf.image.resize(image, (image_size, image_size), method = 'bicubic')
    return tf.clip_by_value(image, 0.0, 255.0)