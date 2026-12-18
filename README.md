# IA Générative Visuelle — Travaux Pratiques (5IASDRG4)

**Étudiant :** AKAJJAJ Taha  
**Module :** IA Générative Visuelle — Pr. Mohammed El Hassouni  

Ce dépôt regroupe les **8 travaux pratiques** du module, organisés chacun dans un dossier dédié avec l'énoncé PDF et le notebook Jupyter exécuté (`.ipynb`) contenant le code PyTorch, les courbes, les visualisations et les réponses aux questions d'analyse.

## Structure du dépôt

| # | Dossier | Sujet |
|---|---|---|
| 1 | [TP1_Introduction_Modeles_Generatifs](./TP1_Introduction_Modeles_Generatifs) | Modèles probabilistes explicites (Bernoulli, Gaussiennes, GMM/EM), modèle gaussien latent sur images (ACP) et modèles autorégressifs |
| 2 | [TP2_AE_VAE_CVAE_PixelCNN](./TP2_AE_VAE_CVAE_PixelCNN) | Auto-encodeurs (dense, convolutif, débruiteur), VAE / $\beta$-VAE, CVAE sur MNIST et PixelCNN |
| 3 | [TP3_GAN_Espace_Latent](./TP3_GAN_Espace_Latent) | GAN sur données jouets, cGAN convolutif sur MNIST, exploration de l'espace latent DCGAN (LeNet5, SVM, *slerp*, directions sémantiques) |
| 4 | [TP4_StyleGAN](./TP4_StyleGAN) | Mini-StyleGAN (réseau de mapping $Z \to W$, AdaIN, bruit stochastique, troncature, *style mixing*, t-SNE) |
| 5 | [TP5_DDPM_Diffusion_Modeles](./TP5_DDPM_Diffusion_Modeles) | Modèles de diffusion débruiteurs probabilistes (DDPM, U-Net temporel, comparaison $T=100$ vs $T=300$) |
| 6 | [TP6_DDIM_Score_Based](./TP6_DDIM_Score_Based) | Échantillonneur accéléré DDIM, inversion, champ de score 2D et modèle continu VE-SDE (SDE inverse, ODE, Prédicteur–Correcteur) |
| 7 | [TP7_Diffusion_Latente_Texte_Image](./TP7_Diffusion_Latente_Texte_Image) | Diffusion latente texte-image (VAE $32\times 32 \to 4 \times 8 \times 8$, CLIP, *Cross-Attention*, *Classifier-Free Guidance*) |
| 8 | [TP8_Comparaison_Diffusion3D_GAN3D](./TP8_Comparaison_Diffusion3D_GAN3D) | Comparaison équitable Diffusion 3D vs GAN 3D sur grilles de voxels $32^3$ (MMD, COV, 1-NNA, coût & frugalité) |

## Environnement & Exécution

Les notebooks ont été exécutés avec Python 3.12 et PyTorch CUDA (`torch 2.5.1+cu121`) sur GPU NVIDIA GeForce RTX 4060 Laptop (8 Go VRAM).

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install transformers==4.49.0 diffusers==0.32.2 accelerate==1.4.0 torch_geometric==2.6.1
```
