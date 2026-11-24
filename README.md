# Unsupervised Feature Learning: SOM vs. RBM vs. VAE

How much useful structure can three classic unsupervised models pull out of Fashion-MNIST without seeing a single label? Each one compresses 784-pixel images into a learned representation, and the representations are scored by how well standard classifiers do on top of them.

Built for **MET CS 788** at Boston University.

## Pipeline

```
Fashion-MNIST (10k images, 784 px)
        │  80/20 stratified split
        ├── Self-Organizing Map   10×10 grid → 2-D best-matching-unit coordinates
        ├── Bernoulli RBM         128 hidden units → hidden activation probabilities
        └── Variational Autoencoder 784→256→128→64 latent mean (KL-annealed)
                 │
                 ▼
     Random Forest & AdaBoost trained on each representation
     → test accuracy vs. the raw-pixel baseline
```

## Design notes

- **SOM (MiniSom):** PCA-initialized weights, 5,000 iterations. A deliberately extreme compression to 2 dimensions, to test how much class structure survives a topological map.
- **RBM (scikit-learn):** 128 binary hidden units trained with persistent contrastive divergence for 20 epochs.
- **VAE (Keras, custom `train_step`):** reparameterization-trick sampling layer, binary cross-entropy reconstruction loss, and a **KL-annealing callback** that ramps the KL weight from 0 to 1 over the first 10 epochs. Annealing keeps the KL term from crushing the latent space early, a failure known as posterior collapse.
- **Fair comparison:** all encoders are fit on the training split only, and every classifier is scored on the same held-out 20%.
- Training time is logged for each encoder.

## Run it

```bash
pip install -r requirements.txt
python compare_encoders.py
```

Fashion-MNIST downloads automatically through Keras. The script runs on CPU in a few minutes.

## Tech

Python · TensorFlow / Keras · scikit-learn · MiniSom · NumPy
