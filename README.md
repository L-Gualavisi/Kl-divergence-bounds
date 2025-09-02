# Kl-divergence-bounds
We implemented a diffusion model based on the Ornstein–Uhlenbeck process using **JAX**, **Haiku**, and **Optax**. The code is a modification of the implementation done by [Deborto](https://github.com/vdeborto/lab-session-generative-modeling/blob/main/tp_1_tofill.ipynb). The procedure is as follows:

- Generation of two-dimensional synthetic datasets (circles, Gaussian distributions);  
- Definition of the Ornstein–Uhlenbeck stochastic differential equation (SDE) and its associated reverse process;  
- Approximation of the score function by a multilayer perceptron (MLP), trained with the *denoising score matching* method, using **Optax** for optimization and **JAX**’s **JIT** compilation for computational acceleration;  
- Periodic sampling from the trained model to compare the generated data with the target distribution.
