## Goal

### Core method

Train a large, supervised deep convolutional neural network on ImageNet/ILSVRC using:

- Eight learned layers:
  - Five convolutional layers.
  - Three fully connected layers.
  - A final 1000-way softmax.
- Rectified Linear Units (ReLUs) after every convolutional and fully connected layer.
- Local response normalization after the first and second convolutional layers.
- Overlapping max-pooling after the first, second, and fifth convolutional layers.
- A two-GPU split with restricted cross-GPU connectivity.
- Dropout in the first two fully connected layers.
- Label-preserving data augmentation:
  - Random image translations and horizontal reflections.
  - PCA-based RGB intensity/color perturbation.
- Stochastic gradient descent with momentum and weight decay.
- A manually scheduled learning rate, reduced when validation error stops improving.
- Test-time prediction averaging over ten spatially shifted and reflected image patches.

The paper specifically implements and evaluates a network with approximately **60 million parameters**, **650,000 neurons**, and **eight weight-bearing layers**.

### Training objective

The network is trained with the **multinomial logistic regression objective**, equivalent to maximizing the average log-probability of the correct class over training examples.

No explicit auxiliary losses, loss-weight coefficients, label smoothing, or class-balancing terms are mentioned.

### Evaluation

Evaluate classification performance using:

- **Top-1 error rate**: fraction of examples whose highest-probability class is incorrect.
- **Top-5 error rate**: fraction of examples whose correct class is not among the five highest-probability classes.

The principal ILSVRC-2010 model is evaluated on the 150,000-image test set. ILSVRC-2012 results are additionally reported on validation and competition test sets, with validation and test error observed to differ by no more than approximately 0.1%.

For the final ILSVRC-2010 model, test-time prediction averages the softmax outputs from **10 patches**:

- Four corner 224×224 patches.
- One center 224×224 patch.
- Horizontal reflections of all five patches.

The paper also studies:

- A five-CNN prediction ensemble.
- CNNs pre-trained on the full ImageNet Fall 2011 release and fine-tuned on ILSVRC-2012.
- A seven-model ensemble combining five ILSVRC-trained CNNs with two models pre-trained on ImageNet Fall 2011.
- Evaluation on the Fall 2009 ImageNet dataset with 10,184 categories.

---

# Configuration

## 1. Dataset

### ImageNet and ILSVRC

| Dataset/split | Explicit configuration |
|---|---|
| Full ImageNet | Over 15 million labeled, high-resolution images in roughly 22,000 categories |
| ImageNet Fall 2011 release | 15 million images, 22,000 categories; used for pre-training in the ILSVRC-2012 experiments |
| ImageNet Fall 2009 | 8.9 million images, 10,184 categories |
| ILSVRC-2010 training | Roughly 1.2 million images |
| ILSVRC-2010 validation | 50,000 images |
| ILSVRC-2010 test | 150,000 images |
| ILSVRC categories | 1,000 categories |
| Images per category | Roughly 1,000 images per category in the ILSVRC subset |

ImageNet images were collected from the web and labeled by human annotators using Amazon Mechanical Turk.

### Fall 2009 split

For the Fall 2009 dataset:

- **Training:** one-half of the images.
- **Testing:** one-half of the images.

The paper notes that there was no established test set and that its split consequently differs from those used by previous authors.

### Image preprocessing

Images have variable resolutions, so the system performs the following preprocessing:

1. Resize each image so that its **shorter side is 256 pixels**.
2. Extract the central **256×256** patch.
3. Subtract the mean pixel activity computed over the training set from every pixel.
4. Train on centered raw RGB values.

No other image preprocessing is applied.

### Input tensor

The network input used by the convolutional architecture is:

- **224×224×3**, corresponding to the augmented training patch.
- Total input dimensionality: **150,528**.

---

## 2. Data augmentation

### Translation and horizontal reflection

During training:

- Extract random **224×224** patches from each **256×256** image.
- Include horizontal reflections of the extracted patches.
- Generate patches online on the CPU while the GPU processes the previous batch, so transformed images do not need to be stored on disk.

The paper states that this effectively increases the training-set size by a factor of **2048**, although the resulting examples are highly interdependent.

### PCA-based RGB intensity augmentation

PCA is performed over RGB pixel values in the ImageNet training set. For each training image:

- Compute the 3×3 RGB covariance matrix.
- Obtain its three eigenvectors \(\mathbf p_i\) and eigenvalues \(\lambda_i\).
- Draw each perturbation coefficient \(\alpha_i\) from a Gaussian distribution with:
  - Mean: **0**
  - Standard deviation: **0.1**
- Add the following vector to every RGB pixel:

\[
[\mathbf p_1,\mathbf p_2,\mathbf p_3]
[\alpha_1\lambda_1,\alpha_2\lambda_2,\alpha_3\lambda_3]^T
\]

Each \(\alpha_i\) is drawn once for all pixels in a given image and redrawn when that image is used again.

The paper reports that this augmentation reduces top-1 error by **over 1%**.

### Test-time augmentation

For each test image:

1. Extract five 224×224 patches:
   - Four corner patches.
   - One center patch.
2. Extract the horizontal reflection of each patch.
3. Run all ten patches through the network.
4. Average the ten softmax prediction vectors.

---

## 3. Model architecture

### Overall structure

Eight learned layers are used:

1. Conv1
2. Conv2
3. Conv3
4. Conv4
5. Conv5
6. Fully connected layer 1
7. Fully connected layer 2
8. Fully connected layer 3

A **1000-way softmax** follows the last fully connected layer.

The reported neuron counts for the layers after the input are:

**253,440 → 186,624 → 64,896 → 64,896 → 43,264 → 4,096 → 4,096 → 1,000**

Total network size:

- **60 million parameters**
- **650,000 neurons**

### Layer definitions

| Layer | Configuration explicitly stated |
|---|---|
| Input | 224×224×3 |
| Conv1 | 96 kernels, each 11×11×3, stride 4 |
| Conv2 | 256 kernels, each 5×5×48 |
| Conv3 | 384 kernels, each 3×3×256 |
| Conv4 | 384 kernels, each 3×3×192 |
| Conv5 | 256 kernels, each 3×3×192 |
| FC1 | 4,096 neurons |
| FC2 | 4,096 neurons |
| FC3 | 4,096 neurons |
| Output | 1,000-way softmax |

The convolution padding scheme and the strides of layers other than Conv1 are not explicitly specified in the supplied text.

### Nonlinearity

- ReLU is applied to the output of **every convolutional layer** and **every fully connected layer**.
- Activation function:

\[
f(x)=\max(0,x)
\]

### Response normalization placement

Local response normalization is applied after ReLU in:

- Conv1
- Conv2

No response normalization is applied after Conv3, Conv4, or Conv5.

### Pooling placement

Overlapping max-pooling follows:

- The response-normalized Conv1 output.
- The response-normalized Conv2 output.
- Conv5.

Conv3, Conv4, and Conv5 have no intervening pooling or normalization layers between them.

### Pooling parameters

Overlapping pooling is used throughout:

- Pooling neighborhood: \(3\times3\)
- Stride: \(2\)

Thus:

\[
s=2,\qquad z=3
\]

The comparison baseline is non-overlapping pooling with \(s=2\) and \(z=2\).

The paper reports that overlapping pooling improves error by:

- Top-1: **0.4%**
- Top-5: **0.3%**

relative to the non-overlapping baseline.

### Dropout placement

Dropout is applied in:

- The first fully connected layer.
- The second fully connected layer.

It is not applied in the convolutional layers or the final fully connected layer.

### Fully connected connectivity

Each fully connected layer is connected to all neurons in the preceding layer.

---

## 4. Local response normalization

For ReLU activation \(a^i_{x,y}\), response-normalized activation is:

\[
b^i_{x,y} =
\frac{a^i_{x,y}}
{\left(
k+\alpha
\sum_{j=\max(0,i-n/2)}^{\min(N-1,i+n/2)}
(a^j_{x,y})^2
\right)^\beta}
\]

Where:

- \(i\) is the kernel-map index.
- \(N\) is the total number of kernels in the layer.
- The sum covers \(n\) adjacent kernel maps at the same spatial position.
- Kernel-map ordering is fixed before training.

### Hyperparameters

| Parameter | Value |
|---|---:|
| \(k\) | 2 |
| \(n\) | 5 |
| \(\alpha\) | \(1.0\times10^{-4}\) |
| \(\beta\) | 0.75 |

These values were selected using a validation set.

The paper reports that response normalization improves error by:

- Top-1: **1.4%**
- Top-5: **1.2%**

---

## 5. Multi-GPU configuration

### Hardware

- **2 × NVIDIA GTX 580 3GB GPUs**
- Training time: **5–6 days**
- GPUs communicate directly through their device memory without passing through host memory.

### Splitting scheme

- Approximately half of the kernels or neurons are placed on each GPU.
- Cross-GPU communication occurs only in selected layers.

### Exact connectivity restrictions

- Conv1: 96 kernels split across the two GPUs; Figure 3 states the top 48 kernels were learned on GPU 1 and the bottom 48 on GPU 2.
- Conv2: kernels are connected only to preceding-layer kernel maps residing on the same GPU.
- Conv3: kernels are connected to **all** Conv2 kernel maps across both GPUs.
- Conv4: kernels are connected only to Conv3 kernel maps on the same GPU.
- Conv5: kernels are connected only to Conv4 kernel maps on the same GPU.
- Fully connected layers: each neuron is connected to all neurons in the preceding layer.

The paper reports that the two-GPU model improves over a one-GPU model with half as many kernels in each convolutional layer by:

- Top-1: **1.7%**
- Top-5: **1.2%**

The two-GPU network takes slightly less time to train than the one-GPU comparison network.

---

## 6. Optimization

### Optimizer

Stochastic gradient descent with:

- Batch size: **128**
- Momentum: **0.9**
- Weight decay: **0.0005**

The weight-decay term is described as important for reducing training error, not merely acting as a regularizer.

### Update rule

For each weight \(w\):

\[
v_{i+1} :=
0.9v_i
-0.0005\epsilon w_i
-\epsilon
\left.
\frac{\partial L}{\partial w}
\right|_{w_i,D_i}
\]

\[
w_{i+1} := w_i + v_{i+1}
\]

Where:

- \(i\) is the iteration index.
- \(v\) is the momentum variable.
- \(\epsilon\) is the learning rate.
- \(D_i\) is the batch of 128 examples.
- The derivative term is averaged over the batch.

### Learning rate

- Initial learning rate: **0.01**
- The same learning rate is used for all layers.
- The learning rate is adjusted manually during training.
- Heuristic: divide the learning rate by **10** when validation error stops improving.
- The learning rate was reduced **three times** before training ended.

A separate learning rate was not specified for each layer, and no optimizer such as Adam is used.

### Training duration

- Approximately **90 cycles** through the 1.2-million-image training set.
- Approximately **5–6 days** on two GTX 580 3GB GPUs.

No explicit number of SGD iterations or batches is provided.

---

## 7. Weight initialization

### Weights

Weights in every layer are initialized from a zero-mean Gaussian distribution with:

- Standard deviation: **0.01**

No Xavier, Kaiming, or zero initialization is used for the weights.

### Biases

| Layers | Initial bias |
|---|---:|
| Conv2 | 1 |
| Conv4 | 1 |
| Conv5 | 1 |
| First fully connected hidden layer | 1 |
| Second fully connected hidden layer | 1 |
| Remaining layers | 0 |

Thus, the layers explicitly initialized with bias 0 are Conv1, Conv3, the final fully connected layer, and the softmax output layer.

The constant-1 hidden biases provide positive ReLU inputs and accelerate early learning.

---

## 8. Dropout configuration

- Drop probability: **0.5**
- Applied to the outputs of hidden neurons in FC1 and FC2.
- Dropped neurons:
  - Do not contribute to the forward pass.
  - Do not participate in backpropagation.
- At test time:
  - All neurons are used.
  - Their outputs are multiplied by **0.5**.

Dropout approximately doubles the number of iterations needed for convergence.

---

## 9. Training and pre-training procedures

### Principal ILSVRC-2010 model

1. Train the eight-layer CNN on the 1.2-million-image ILSVRC-2010 training set.
2. Use online translation/reflection and PCA-based RGB augmentation.
3. Train for roughly 90 cycles.
4. Apply ten-patch prediction averaging at test time.

### ILSVRC-2012 ensemble experiments

The paper evaluates:

- **1 CNN**
- **5 CNNs**, with prediction averaging
- **1 CNN pre-trained on ImageNet Fall 2011**
- **7 CNNs**, combining:
  - Five CNNs from the ILSVRC-2012 setting.
  - Two CNNs pre-trained on the full ImageNet Fall 2011 release.

The full-release pre-training uses:

- ImageNet Fall 2011: **15 million images, 22,000 categories**
- An additional sixth convolutional layer over the last pooling layer
- Fine-tuning on ILSVRC-2012

The paper does not provide separate learning rates, batch sizes, epoch counts, or other fine-tuning hyperparameters for this stage.

### Fall 2009 model

For the 10,184-class ImageNet Fall 2009 experiment:

- Use the same general CNN architecture but with an additional sixth convolutional layer over the last pooling layer.
- Train on half the dataset and test on half.

---

## 10. Evaluation settings and results

### ILSVRC-2010 test set

Evaluation set:

- **150,000 test images**

| Model | Top-1 error | Top-5 error |
|---|---:|---:|
| Sparse coding | 47.1% | 28.2% |
| SIFT + Fisher Vectors | 45.7% | 25.7% |
| CNN | **37.5%** | **17.0%** |

### ILSVRC-2012 validation and test sets

| Model | Top-1 validation error | Top-5 validation error | Top-5 test error |
|---|---:|---:|---:|
| SIFT + Fisher Vectors | — | — | 26.2% |
| 1 CNN | 40.7% | 18.2% | — |
| 5 CNNs | 38.1% | 16.4% | 16.4% |
| 1 CNN pre-trained on ImageNet Fall 2011 | 39.0% | 16.6% | — |
| 7 CNNs, including pre-trained models | **36.7%** | **15.4%** | **15.3%** |

The paper states that its validation and test error rates differ by no more than approximately **0.1%**.

### ImageNet Fall 2009

Using a 50/50 train/test split:

| Metric | Error |
|---|---:|
| Top-1 | 67.4% |
| Top-5 | 40.9% |

The best previously published results reported in the paper are:

| Metric | Prior error |
|---|---:|
| Top-1 | 78.1% |
| Top-5 | 60.9% |

### Ablation effects

| Component/configuration | Reported error improvement |
|---|---|
| Two-GPU architecture versus one-GPU model with half the kernels | Top-1: 1.7%; top-5: 1.2% |
| Local response normalization | Top-1: 1.4%; top-5: 1.2% |
| Overlapping pooling \(s=2,z=3\) versus non-overlapping \(s=2,z=2\) | Top-1: 0.4%; top-5: 0.3% |
| PCA-based RGB augmentation | Top-1: over 1% |

### Depth ablation

- Removing any convolutional layer degrades performance.
- Removing any of the middle convolutional layers causes an approximately **2% top-1 error increase**.
- Each convolutional layer contains no more than **1% of the model’s parameters**.

### Qualitative evaluation

The paper additionally examines:

- Top-5 predictions for ILSVRC-2010 test images.
- Nearest-neighbor retrieval using Euclidean distance between **4096-dimensional** last-hidden-layer feature vectors.
- Six nearest training images for each of five test images in the illustrated example.
- Learned Conv1 filters for qualitative inspection.

---

## 11. Settings not specified in the paper

The supplied text does not explicitly state:

- Convolution padding.
- Convolution strides except for Conv1.
- Exact number of SGD iterations.
- A step-based or epoch-based learning-rate schedule beyond the manual divide-by-10 heuristic.
- Random-seed settings.
- Exact fine-tuning duration or learning rate for ImageNet Fall 2011 pre-training to ILSVRC-2012.
- The number of models used for the qualitative nearest-neighbor retrieval beyond the illustrated six-neighbor example.
- Explicit class weighting, auxiliary-loss coefficients, label smoothing, gradient clipping, or early stopping.