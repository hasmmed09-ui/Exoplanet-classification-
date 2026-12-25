"""Multi-branch network: local / global / odd-even / secondary / centroid / metadata."""
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras import metrics as keras_metrics


@tf.keras.utils.register_keras_serializable(package="exovet")
class PhysicsAugmentedMemoryLayer(layers.Layer):
    """Trainable prototype memory bank with an orthogonality penalty (used on the local branch)."""

    def __init__(self, memory_size=32, feature_dim=32, orthogonality_weight=0.0001, **kwargs):
        super().__init__(**kwargs)
        self.memory_size = memory_size
        self.feature_dim = feature_dim
        self.orthogonality_weight = orthogonality_weight
        # Trainable physics prototype memory bank
        self.memory = self.add_weight(
            shape=(memory_size, feature_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="physics_memory_bank"
        )
        self.forget_dense = layers.Dense(feature_dim, activation="sigmoid", name="forget_gate")

    def get_config(self):
        config = super().get_config()
        config.update({
            "memory_size": self.memory_size,
            "feature_dim": self.feature_dim,
            "orthogonality_weight": self.orthogonality_weight
        })
        return config

    def call(self, inputs):
        # 1. L2 Normalize inputs and memory slots
        norm_inputs = tf.nn.l2_normalize(inputs, axis=-1)
        norm_memory = tf.nn.l2_normalize(self.memory, axis=-1)
        # 2. Cosine similarity & Softmax Attention
        similarity = tf.matmul(norm_inputs, norm_memory, transpose_b=True)
        attention_weights = tf.nn.softmax(similarity, axis=-1)
        # 3. Retrieve context & apply selective forget gate
        memory_context = tf.matmul(attention_weights, self.memory)
        forget_gate = self.forget_dense(inputs)
        filtered_context = memory_context * forget_gate
        # 4. PHYSICS PENALTY: Force memory slots to be orthogonal (non-redundant prototypes)
        # M @ M^T should be close to the Identity matrix I
        gram_matrix = tf.matmul(norm_memory, norm_memory, transpose_b=True)
        identity = tf.eye(self.memory_size)
        ortho_loss = tf.reduce_mean(tf.square(gram_matrix - identity))
        # Add the loss term dynamically to the layer
        self.add_loss(self.orthogonality_weight * ortho_loss)
        return layers.concatenate([inputs, filtered_context])


def build_exominer_style_network(local_shape=(201, 1), global_shape=(2001, 1),
                                 oddeven_shape=(201, 2), sec_shape=(201, 1),
                                 centroid_shape=(201, 1), meta_shape=(14,)):
    # Local Branch
    in_local = layers.Input(shape=local_shape, name="input_local")
    x_loc = layers.GaussianNoise(0.01)(in_local)
    x_loc = layers.Conv1D(16, 11, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x_loc)
    x_loc = layers.MaxPooling1D(2)(x_loc)
    x_loc = layers.Conv1D(16, 5)(x_loc)
    x_loc = layers.Activation("relu")(x_loc)
    x_loc = layers.SpatialDropout1D(0.2)(x_loc)
    x_loc = layers.MaxPooling1D(2)(x_loc)
    x_loc = layers.GlobalAveragePooling1D()(x_loc)
    loc_features = layers.Dense(8, activation="relu")(x_loc)
    loc_mem = PhysicsAugmentedMemoryLayer(memory_size=32, feature_dim=8, name="physics_memory")(loc_features)

    # Global Branch
    in_global = layers.Input(shape=global_shape, name="input_global")
    x_glob = layers.Conv1D(16, 15)(in_global)
    x_glob = layers.Activation("relu")(x_glob)
    x_glob = layers.MaxPooling1D(4)(x_glob)
    x_glob = layers.Conv1D(32, 7)(x_glob)
    x_glob = layers.Activation("relu")(x_glob)
    x_glob = layers.SpatialDropout1D(0.2)(x_glob)
    x_glob = layers.MaxPooling1D(4)(x_glob)
    x_glob = layers.GlobalAveragePooling1D()(x_glob)
    glob_features = layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x_glob)

    # Odd/Even Diagnostic Branch
    in_oe = layers.Input(shape=oddeven_shape, name="input_oddeven")
    x_oe = layers.Conv1D(16, 9, activation="relu")(in_oe)
    x_oe = layers.MaxPooling1D(2)(x_oe)
    x_oe = layers.GlobalAveragePooling1D()(x_oe)
    oe_features = layers.Dense(8, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x_oe)

    # Secondary Eclipse Branch
    in_sec = layers.Input(shape=sec_shape, name="input_sec")
    x_sec = layers.Conv1D(16, 9)(in_sec)
    x_sec = layers.Activation("relu")(x_sec)
    x_sec = layers.MaxPooling1D(2)(x_sec)
    x_sec = layers.GlobalAveragePooling1D()(x_sec)
    sec_features = layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x_sec)

    # Centroid Offset Branch
    in_centroid = layers.Input(shape=centroid_shape, name="input_centroid")
    x_cent = layers.Conv1D(16, 9)(in_centroid)
    x_cent = layers.Activation("relu")(x_cent)
    x_cent = layers.MaxPooling1D(2)(x_cent)
    x_cent = layers.Conv1D(16, 5)(x_cent)
    x_cent = layers.Activation("relu")(x_cent)
    x_cent = layers.SpatialDropout1D(0.2)(x_cent)
    x_cent = layers.MaxPooling1D(2)(x_cent)
    x_cent = layers.GlobalAveragePooling1D()(x_cent)
    cent_features = layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x_cent)

    # Metadata Branch
    in_meta = layers.Input(shape=meta_shape, name="input_metadata")
    meta_features = layers.Dense(32, activation="relu")(in_meta)
    meta_features = layers.Dense(16, activation="relu")(meta_features)

    # Fusion
    fused = layers.Concatenate()([loc_mem, glob_features, oe_features, sec_features, cent_features, meta_features])
    x_fuse = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.001))(fused)
    x_fuse = layers.Dropout(0.3)(x_fuse)
    x_fuse = layers.Dense(16, activation="relu")(x_fuse)
    output = layers.Dense(1, activation="sigmoid", name="exoplanet_prediction")(x_fuse)

    model = models.Model(
        inputs=[in_local, in_global, in_oe, in_sec, in_centroid, in_meta],
        outputs=output,
        name="ExoMiner_Style_Network",
    )
    return model


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3, clipnorm=0.5),
        loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0, alpha=0.5),
        metrics=[
            keras_metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model
