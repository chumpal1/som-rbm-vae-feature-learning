"""Unsupervised feature learning on Fashion-MNIST: SOM vs. RBM vs. VAE.

Each encoder is trained without labels on the training split, used to encode
both splits, and then judged by how well two downstream classifiers
(Random Forest, AdaBoost) do on the held-out test split.

Usage:
    python compare_encoders.py
"""
import time

import numpy as np
import tensorflow as tf
from minisom import MiniSom
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import BernoulliRBM
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist

SEED = 42
N_SAMPLES = 10_000
LATENT_DIM = 64

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# ---------------------------------------------------------------------------
# Data: 10k Fashion-MNIST images, flattened to 784 and scaled to [0, 1]
# ---------------------------------------------------------------------------
(X_all, y_all), _ = fashion_mnist.load_data()
X = X_all[:N_SAMPLES].reshape(-1, 784) / 255.0
y = y_all[:N_SAMPLES]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
timings = {}

# ---------------------------------------------------------------------------
# SOM: 10x10 map, each image encoded as its best-matching unit (2-D coords)
# ---------------------------------------------------------------------------
print("Training SOM...")
som = MiniSom(10, 10, 784, sigma=1.5, learning_rate=0.5, random_seed=SEED)
som.pca_weights_init(X_train)
start = time.time()
som.train(X_train, num_iteration=5000)
timings["SOM"] = time.time() - start
encode_som = lambda data: np.array([som.winner(x) for x in data])
S_train, S_test = encode_som(X_train), encode_som(X_test)

# ---------------------------------------------------------------------------
# RBM: 128 binary hidden units, hidden-unit probabilities as features
# ---------------------------------------------------------------------------
print("\nTraining RBM...")
rbm = BernoulliRBM(n_components=128, learning_rate=0.01, n_iter=20,
                   random_state=SEED, verbose=True)
start = time.time()
rbm.fit(X_train)
timings["RBM"] = time.time() - start
R_train, R_test = rbm.transform(X_train), rbm.transform(X_test)

# ---------------------------------------------------------------------------
# VAE: 784-256-128 encoder, 64-D latent mean as features, KL annealing
# ---------------------------------------------------------------------------
print("\nTraining VAE...")


class Sampling(layers.Layer):
    """Reparameterization trick: z = mu + sigma * eps."""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


encoder_inputs = layers.Input(shape=(784,))
h = layers.Dense(256, activation="relu")(encoder_inputs)
h = layers.Dense(128, activation="relu")(h)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(h)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(h)
z = Sampling()([z_mean, z_log_var])
encoder = models.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

decoder_inputs = layers.Input(shape=(LATENT_DIM,))
h = layers.Dense(128, activation="relu")(decoder_inputs)
h = layers.Dense(256, activation="relu")(h)
decoder_outputs = layers.Dense(784, activation="sigmoid")(h)
decoder = models.Model(decoder_inputs, decoder_outputs, name="decoder")


class VAE(models.Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.kl_weight = tf.Variable(0.0, trainable=False, dtype=tf.float32)  # annealed

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            recon_loss = tf.reduce_mean(
                tf.reduce_sum(tf.keras.losses.binary_crossentropy(data, reconstruction)))
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1))
            total_loss = recon_loss + self.kl_weight * kl_loss
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return {"loss": total_loss, "recon_loss": recon_loss,
                "kl_loss": kl_loss, "kl_weight": self.kl_weight}


class KLAnnealing(tf.keras.callbacks.Callback):
    """Ramp the KL weight from 0 to 1 over the first half of training (avoids posterior collapse)."""
    def __init__(self, vae, total_epochs=20):
        super().__init__()
        self.vae = vae
        self.total_epochs = total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        self.vae.kl_weight.assign(min(1.0, epoch / (self.total_epochs * 0.5)))


vae = VAE(encoder, decoder)
vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
start = time.time()
vae.fit(X_train, epochs=20, batch_size=128, verbose=1,
        callbacks=[KLAnnealing(vae, total_epochs=20)])
timings["VAE"] = time.time() - start
V_train = encoder.predict(X_train, verbose=0)[0]
V_test = encoder.predict(X_test, verbose=0)[0]

# ---------------------------------------------------------------------------
# Downstream evaluation on the held-out split
# ---------------------------------------------------------------------------
feature_sets = {
    "Original (784d)": (X_train, X_test),
    "SOM (2d)": (S_train, S_test),
    "RBM (128d)": (R_train, R_test),
    "VAE (64d)": (V_train, V_test),
}

print("\nTraining time:", {k: f"{v:.1f}s" for k, v in timings.items()})
print("\n── Test accuracy ──")
for name, (F_train, F_test) in feature_sets.items():
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(F_train, y_train)
    ab = AdaBoostClassifier(n_estimators=100, random_state=SEED).fit(F_train, y_train)
    print(f"{name:16s} RF: {accuracy_score(y_test, rf.predict(F_test)):.4f} | "
          f"AdaBoost: {accuracy_score(y_test, ab.predict(F_test)):.4f}")
