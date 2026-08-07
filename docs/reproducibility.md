# Reproducibility

The method implemented here follows Algorithm 1: compute predicted classes, partition each feature by predicted class, compute class-conditional empirical CDFs, take the KS supremum distance as raw importance, then normalize across features.

Reported selected model settings: MLP LR 0.0005 / 64 units / 2 layers; CNN LR 0.001 / 2 conv layers / 16 filters; Transformer LR 0.001 / 2 heads / 2 layers / d_model 64; Autoencoder LR 0.001 / bottleneck 32.
