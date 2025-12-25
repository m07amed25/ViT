# Vision Transformer (ViT) from Scratch

A PyTorch implementation of the Vision Transformer (ViT) architecture for image classification, trained on the MNIST dataset.

![Training Results](plots/vit_training_results.png)

## Overview

This project implements the Vision Transformer architecture as described in the paper ["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"](https://arxiv.org/abs/2010.11929). The model is trained from scratch on MNIST to classify handwritten digits (0-9).

## Architecture

The ViT model consists of the following components:

1. **Patch Embedding**: Splits the input image into fixed-size patches and projects them into an embedding space using a convolutional layer
2. **Positional Embedding**: Learnable positional embeddings added to patch embeddings
3. **CLS Token**: A learnable classification token prepended to the sequence
4. **Transformer Encoder**: Stack of transformer encoder blocks with multi-head self-attention and MLP layers
5. **MLP Head**: Final classification head that maps the CLS token representation to class logits

### Model Configuration

| Parameter            | Value |
| -------------------- | ----- |
| Image Size           | 28×28 |
| Patch Size           | 4×4   |
| Number of Patches    | 49    |
| Token Dimension      | 64    |
| Number of Heads      | 8     |
| Transformer Blocks   | 6     |
| MLP Hidden Dimension | 256   |
| Dropout              | 0.1   |

## Project Structure

```
ViT/
├── README.md
├── notebooks/
│   └── VisionTransformer_(ViT).ipynb    # Main implementation notebook
└── plots/
    ├── vit_training_results.png          # Training metrics visualization
    └── preds.png                          # Sample predictions
```

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- NumPy
- Matplotlib
- tqdm
- scikit-learn
- seaborn

Install dependencies:

```bash
pip install torch torchvision numpy matplotlib tqdm scikit-learn seaborn
```

## Usage

1. Open the Jupyter notebook:

   ```bash
   jupyter notebook notebooks/VisionTransformer_(ViT).ipynb
   ```

2. Run all cells to:
   - Download the MNIST dataset
   - Build the ViT model
   - Train for 5 epochs
   - Evaluate and visualize results

## Training Details

- **Optimizer**: AdamW with weight decay (1e-4)
- **Learning Rate**: 1e-3 with Cosine Annealing scheduler
- **Batch Size**: 128
- **Epochs**: 5
- **Data Augmentation**: Random rotation (±10°) and translation (10%)
- **Gradient Clipping**: Max norm of 1.0

## Results

The model achieves competitive accuracy on MNIST after just 5 epochs of training. The training process generates:

- **Loss curves**: Training and validation loss over epochs
- **Accuracy curves**: Training and validation accuracy over epochs
- **Confusion matrix**: Detailed breakdown of predictions vs ground truth
- **Per-class accuracy**: Individual accuracy for each digit class (0-9)
- **Sample predictions**: Visual examples of model predictions

![Sample Predictions](plots/preds.png)

## Key Features

- **Pre-LN Architecture**: Uses pre-layer normalization for more stable training
- **Learnable Positional Embeddings**: Position information is learned during training
- **Weight Initialization**: Truncated normal initialization for cls token and positional embeddings
- **Model Checkpointing**: Saves the best model based on validation accuracy

## Notes

- [Miro Board Notes](https://miro.com/app/board/uXjVGXWxUlM=/)

## References

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) - Dosovitskiy et al., 2020
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al., 2017
