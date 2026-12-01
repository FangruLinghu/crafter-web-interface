# Equations

The paper does **not assign explicit equation numbers**. The displayed and inline mathematical expressions below are reproduced as unnumbered equations. Equation labels below are added for reference only.

## 1. Standard saturating neuron nonlinearities

\[
f(x)=\tanh(x)
\]

\[
f(x)=\frac{1}{1+e^{-x}}
\]

- \(x\): neuron input.
- \(f(x)\): neuron output.
- \(\tanh\): hyperbolic tangent activation.
- The second expression is the logistic sigmoid activation.

These activations are used as the conventional alternatives against which ReLUs are compared.

## 2. Rectified Linear Unit

\[
f(x)=\max(0,x)
\]

- \(x\): neuron input.
- \(f(x)\): ReLU output.
- Negative inputs are mapped to zero; positive inputs pass through unchanged.

## 3. Local response normalization

\[
b_{x,y}^{i}
=
\frac{a_{x,y}^{i}}
{\left(
k+\alpha
\sum_{j=\max(0,i-n/2)}^{\min(N-1,i+n/2)}
(a_{x,y}^{j})^{2}
\right)^{\beta}}
\]

- \(a_{x,y}^{i}\): activity of kernel/neuron \(i\) at spatial position \((x,y)\), after applying ReLU.
- \(b_{x,y}^{i}\): response-normalized activity.
- \(i\): index of the current kernel map.
- \(j\): index of a neighboring kernel map in the normalization window.
- \(x,y\): spatial coordinates.
- \(N\): total number of kernels in the layer.
- \(n\): number of adjacent kernel maps included in the normalization sum.
- \(k\): additive normalization constant.
- \(\alpha\): multiplicative scaling constant.
- \(\beta\): exponent applied to the normalization denominator.
- Values used in the paper:
  \[
  k=2,\qquad n=5,\qquad \alpha=10^{-4},\qquad \beta=0.75.
  \]

Response normalization is applied after ReLU in the first and second convolutional layers.

## 4. Overlapping-pooling geometry

The paper defines pooling-unit spacing \(s\), pooling-window size \(z\), and distinguishes:

\[
s=z \quad \Longrightarrow \quad \text{traditional non-overlapping pooling}
\]

\[
s<z \quad \Longrightarrow \quad \text{overlapping pooling}
\]

- \(s\): distance, in pixels, between neighboring pooling units.
- \(z\): width/height of the square pooling neighborhood.
- The network uses:
  \[
  s=2,\qquad z=3.
  \]
- The non-overlapping comparison uses:
  \[
  s=2,\qquad z=2.
  \]

## 5. RGB pixel vector

\[
I_{xy}=
\begin{bmatrix}
I_{xy}^{R} & I_{xy}^{G} & I_{xy}^{B}
\end{bmatrix}^{T}
\]

- \(I_{xy}\): RGB intensity vector at pixel \((x,y)\).
- \(I_{xy}^{R}, I_{xy}^{G}, I_{xy}^{B}\): red, green, and blue intensity values.

## 6. PCA-based color/intensity augmentation

\[
I_{xy}
\leftarrow
I_{xy}
+
\begin{bmatrix}
\mathbf p_1 & \mathbf p_2 & \mathbf p_3
\end{bmatrix}
\begin{bmatrix}
\alpha_1\lambda_1 &
\alpha_2\lambda_2 &
\alpha_3\lambda_3
\end{bmatrix}^{T}
\]

Equivalently, the added perturbation is

\[
\Delta I_{xy}
=
\alpha_1\lambda_1\mathbf p_1+
\alpha_2\lambda_2\mathbf p_2+
\alpha_3\lambda_3\mathbf p_3.
\]

- \(\mathbf p_i\): \(i\)-th principal eigenvector of the \(3\times3\) covariance matrix of RGB pixel values over the training set.
- \(\lambda_i\): eigenvalue corresponding to \(\mathbf p_i\).
- \(\alpha_i\): random augmentation coefficient.
- Each \(\alpha_i\) is sampled from a zero-mean Gaussian with standard deviation \(0.1\).
- A coefficient is sampled once per image and reused for all pixels in that image; it is redrawn the next time the image is used.
- This augmentation is applied during training only.

## 7. Momentum SGD with weight decay

\[
v_{i+1}
=
0.9\,v_i
-
0.0005\,\epsilon\,w_i
-
\epsilon
\left.
\frac{\partial L}{\partial w}
\right|_{w_i,D_i}
\]

\[
w_{i+1}=w_i+v_{i+1}
\]

- \(i\): iteration index.
- \(v_i\): momentum velocity for weight \(w\).
- \(w_i\): current value of the weight.
- \(w_{i+1}\): updated weight.
- \(\epsilon\): learning rate.
- \(L\): objective function.
- \(D_i\): \(i\)-th training batch.
- \[
  \left.\frac{\partial L}{\partial w}\right|_{w_i,D_i}
  \]
  is the average gradient over batch \(D_i\), evaluated at \(w_i\).
- Momentum coefficient: \(0.9\).
- Weight-decay coefficient: \(0.0005\).
- Batch size: 128.

## 8. Multinomial logistic-regression objective

The paper states that the network maximizes the multinomial logistic-regression objective, equivalent to maximizing the average log-probability of the correct class:

\[
\max_{\theta}\;
\frac{1}{|D|}
\sum_{x\in D}
\log P_\theta(y_x\mid x).
\]

- \(D\): training set.
- \(x\): input image.
- \(y_x\): correct class label.
- \(P_\theta(y_x\mid x)\): softmax probability assigned to the correct class.
- \(\theta\): all network parameters.

No explicit equation for the softmax was printed, but the final layer is described as a 1000-way softmax.

## 9. Dropout training and inference

Training-time hidden-neuron masking:

\[
m_j\sim \operatorname{Bernoulli}(0.5),
\qquad
h_j^{\text{drop}}=m_jh_j.
\]

- \(h_j\): output of hidden neuron \(j\).
- \(m_j\): binary mask.
- A dropped neuron contributes neither to the forward pass nor to backpropagation.

Test-time scaling:

\[
h_j^{\text{test}}=0.5\,h_j.
\]

- All neurons are used at test time.
- Their outputs are multiplied by \(0.5\) as an approximation to the geometric mean of the predictive distributions of the exponentially many dropout subnetworks.

## 10. Classification and error definitions

For an image \(x\), the model predicts the class with the largest softmax probability:

\[
\hat y=\arg\max_c P(c\mid x).
\]

Top-\(k\) correctness is:

\[
\operatorname{Correct}_k(x)
=
\begin{cases}
1, & y_x\in\{\hat y_{1},\hat y_{2},\ldots,\hat y_k\},\\
0, & \text{otherwise},
\end{cases}
\]

and top-\(k\) error is:

\[
E_k
=
1-\frac{1}{|D|}
\sum_{x\in D}\operatorname{Correct}_k(x).
\]

- \(P(c\mid x)\): class probability.
- \(\hat y_1,\ldots,\hat y_k\): the \(k\) highest-probability predicted labels.
- \(E_k\): top-\(k\) error rate.
- The paper reports top-1 and top-5 errors.

---

# Algorithms

The paper contains **no numbered pseudocode algorithms**. The following named or explicitly described computational procedures are the algorithms that must be implemented to reproduce it.

## A. Image preprocessing and center cropping

1. Load the original variable-resolution RGB image.
2. Resize it so that the shorter image side has length 256 pixels while preserving aspect ratio.
3. Crop the central \(256\times256\) patch.
4. Subtract the training-set mean RGB activity from every pixel.
5. Feed the centered RGB array to the network.

Required data:

- ILSVRC/ImageNet training images.
- Per-channel mean values computed over the training set.

## B. CNN training procedure

1. Construct the eight-layer weighted network:
   - Five convolutional layers.
   - Three fully connected layers.
   - Final 1000-way softmax.
2. Partition selected feature maps across two GTX 580 GPUs:
   - Layer 3 receives inputs from all layer-2 maps across both GPUs.
   - Layer 4 receives inputs only from layer-3 maps on the same GPU.
   - Fully connected layers receive inputs from all neurons in the previous layer.
3. Sample a minibatch of 128 examples.
4. Generate augmented images on the CPU while the GPU processes the previous batch:
   - Random \(224\times224\) crop.
   - Optional horizontal reflection.
   - PCA intensity/color perturbation.
5. Apply dropout masks with probability \(0.5\) to the first two fully connected layers.
6. Perform the forward pass.
7. Compute the average gradient of the multinomial log-loss objective over the minibatch.
8. Update weights using momentum SGD with:
   - Momentum \(0.9\).
   - Weight decay \(0.0005\).
   - Manually selected common learning rate across layers.
9. Monitor validation error.
10. When validation error stops improving, divide the learning rate by 10.
11. Train for approximately 90 passes/cycles over the 1.2 million training images, taking five to six days on two GTX 580 3GB GPUs.

## C. ReLU initialization procedure

1. Initialize all convolutional and fully connected weights from:
   \[
   w\sim\mathcal N(0,0.01^2).
   \]
2. Initialize biases to 1 in:
   - Second convolutional layer.
   - Fourth convolutional layer.
   - Fifth convolutional layer.
   - Both hidden fully connected layers.
3. Initialize biases to 0 in:
   - First convolutional layer.
   - Third convolutional layer.
   - Final 1000-unit fully connected/softmax layer.

## D. Random-crop and reflection augmentation

1. Start from a centered \(256\times256\) image.
2. Extract a random \(224\times224\) patch.
3. Randomly include its horizontal reflection.
4. Use the resulting patch as one training example.
5. Repeat independently for every use of an image.

The paper reports that this augmentation increases the effective training-set size by a factor of 2048.

## E. PCA color/intensity augmentation

1. Collect RGB pixel values from the ImageNet training set.
2. Compute the \(3\times3\) RGB covariance matrix.
3. Compute its three eigenvectors \(\mathbf p_1,\mathbf p_2,\mathbf p_3\) and eigenvalues \(\lambda_1,\lambda_2,\lambda_3\).
4. When an image is sampled for training:
   - Draw \(\alpha_i\sim\mathcal N(0,0.1^2)\), \(i=1,2,3\).
   - Reuse those coefficients for every pixel in that image.
5. Add the resulting perturbation to each RGB pixel.
6. Redraw the coefficients the next time the image is used.

## F. Dropout procedure

### During training

1. Independently mask every hidden neuron in the first two fully connected layers with probability \(0.5\).
2. Run the forward pass using the masked network.
3. Perform backpropagation without the dropped neurons.
4. Use a fresh mask for each presented input/minibatch.

### During testing

1. Remove all masks.
2. Scale the outputs of the first two fully connected layers by \(0.5\).
3. Run the standard test-time ensemble described in Algorithm G.

## G. Test-time patch prediction and ensembling

### Single-network prediction

1. Extract five \(224\times224\) patches from each \(256\times256\) test image:
   - Four corner patches.
   - One center patch.
2. Produce the horizontal reflection of each patch.
3. Classify all ten patches.
4. Average the ten softmax prediction vectors.
5. Return the class with the largest averaged probability.

### Prediction averaging across models

1. Run the ten-patch procedure for each CNN in the ensemble.
2. Average the resulting softmax prediction vectors across CNNs.
3. Return the class with the largest averaged probability.

This procedure is used for the 5-CNN and 7-CNN ILSVRC-2012 results.

## H. ImageNet pretraining and fine-tuning

1. Add a sixth convolutional layer above the final pooling layer.
2. Train the network to classify all 22,000 categories in the ImageNet Fall 2011 release.
3. Use the entire release, approximately 15 million images.
4. Fine-tune the pretrained network on ILSVRC-2012.
5. Evaluate as either a single CNN or as part of a seven-CNN ensemble.

## I. Nearest-neighbor feature retrieval

1. Select a test image.
2. Compute its 4096-dimensional activation vector at the last hidden layer.
3. Compute the same activation vector for training images.
4. Rank training images by Euclidean distance:
   \[
   d(q,x)=\|\mathbf f_q-\mathbf f_x\|_2.
   \]
5. Return the six closest training images.

The paper notes that this metric is inefficient in its original form and proposes learned binary codes as a future improvement, but no such improved retrieval method is experimentally evaluated.

---

# Figures and Tables to Reproduce

## Figure 1: ReLU versus tanh learning speed on CIFAR-10

**Content**

- Learning curves for a four-layer convolutional network.
- Solid line: ReLU network.
- Dashed line: tanh network.
- Horizontal target: \(25\%\) training error.
- Vertical axis: number of training iterations.
- Learning rates independently tuned for the two networks.
- No regularization.
- The ReLU network reportedly reaches \(25\%\) training error approximately six times faster.

**Data needed**

- CIFAR-10 training data.
- Per-iteration training-error measurements for:
  - Four-layer CNN with ReLU.
  - Four-layer CNN with tanh.
- Independently tuned learning rate for each network.

**Models/training needed**

- Four-layer convolutional network architecture used in the paper.
- SGD training implementation.
- ReLU and tanh activation variants.
- No augmentation, dropout, or other regularization.

**Reproduction note**

The exact four-layer architecture and independent learning-rate search values are not specified in the supplied text; these must be recovered from the authors’ implementation or additional historical documentation for an exact replication.

## Figure 2: CNN architecture and two-GPU division

**Content**

- Schematic of the eight weighted layers.
- First five layers are convolutional; last three are fully connected.
- Final 1000-way softmax.
- Placement of layer segments on GPU 1 and GPU 2.
- Cross-GPU connectivity boundaries.
- Response-normalization and max-pooling positions.
- Per-layer neuron counts:
  - Input: 150,528 dimensions.
  - Layer 1: 253,440.
  - Layer 2: 186,624.
  - Layer 3: 64,896.
  - Layer 4: 64,896.
  - Layer 5: 43,264.
  - Layer 6: 4,096.
  - Layer 7: 4,096.
  - Output: 1,000.

**Data needed**

- None for the schematic itself; it is an architecture figure rather than an experimental-results plot.

**Models/configuration needed**

- Conv1: 96 kernels, \(11\times11\times3\), stride 4.
- Conv2: 256 kernels, \(5\times5\times48\), same-GPU input.
- Conv3: 384 kernels, \(3\times3\times256\), cross-GPU input from all layer-2 maps.
- Conv4: 384 kernels, \(3\times3\times192\), same-GPU input.
- Conv5: 256 kernels, \(3\times3\times192\), same-GPU input.
- FC1: 4,096 units.
- FC2: 4,096 units.
- FC3/softmax: 1,000 units.
- ReLU after every weighted layer.
- Local response normalization after Conv1 and Conv2.
- Overlapping max pooling after Conv1, Conv2, and Conv5.
- Two-GPU partition matching Figure 2.

## Figure 3: Learned first-layer convolutional kernels

**Content**

- 96 learned \(11\times11\times3\) first-layer kernels.
- Top 48 assigned to GPU 1.
- Bottom 48 assigned to GPU 2.
- Kernels exhibit frequency selectivity, orientation selectivity, and colored-blob structure.
- GPU 1 kernels are described as mostly color-agnostic and GPU 2 kernels as mostly color-specific.

**Data needed**

- ILSVRC-2010 training images.
- Exact mean-subtraction and augmentation pipeline.

**Models/training needed**

- Full two-GPU CNN.
- Correct layer-1 kernel ordering and GPU assignment.
- The visualization must render each learned RGB kernel as an \(11\times11\) image.

**Reproduction note**

Kernel appearance and exact color specialization are stochastic and need not be numerically identical across retraining.

## Figure 4: Qualitative classification and nearest-neighbor retrieval

### Left panel

- Eight ILSVRC-2010 test images.
- Correct label under each image.
- Five highest-probability predicted labels for each image.
- Red bar showing probability assigned to the correct label when it appears among the top five.

### Right panel

- Five ILSVRC-2010 test images in the first column.
- Six nearest training images by Euclidean distance in the 4,096-dimensional last hidden-layer feature space.

**Data needed**

- ILSVRC-2010 test images and labels.
- ILSVRC-2010 training images and labels.
- Exact 1000-class output labels.
- Network’s 4,096-dimensional final hidden-layer activations.

**Models/training needed**

- Trained CNN.
- Ten-patch test-time prediction procedure.
- Softmax probabilities.
- Euclidean nearest-neighbor search over all training examples.

## Table 1: ILSVRC-2010 test-set results

| Model | Top-1 error | Top-5 error |
|---|---:|---:|
| Sparse coding [2] | 47.1% | 28.2% |
| SIFT + FVs [24] | 45.7% | 25.7% |
| CNN | 37.5% | 17.0% |

**Data needed**

- ILSVRC-2010 test set.
- Predictions from:
  - Sparse-coding system.
  - SIFT plus Fisher Vector system.
  - The paper’s CNN.

**Models needed**

- The paper’s full two-GPU CNN.
- For exact baseline reproduction, implementations of the two cited competition systems.
- The same test preprocessing and ten-patch CNN prediction protocol.

## Table 2: ILSVRC-2012 validation and test results

| Model | Top-1 validation | Top-5 validation | Top-5 test |
|---|---:|---:|---:|
| SIFT + FVs [7] | — | — | 26.2% |
| 1 CNN | 40.7% | 18.2% | — |
| 5 CNNs | 38.1% | 16.4% | 16.4% |
| 1 CNN* | 39.0% | 16.6% | — |
| 7 CNNs* | 36.7% | 15.4% | 15.3% |

Asterisks indicate models pretrained on the full ImageNet Fall 2011 release.

**Data needed**

- ILSVRC-2012 training and validation sets.
- ILSVRC-2012 competition test set.
- ImageNet Fall 2011 full training release for starred models.
- Test labels are required to evaluate test errors; ILSVRC-2012 test labels were not publicly available when the paper was written.

**Models needed**

- One independently trained standard CNN.
- Five standard CNNs with averaged predictions.
- One CNN with an added sixth convolution, pretrained on Fall 2011 and fine-tuned on ILSVRC-2012.
- Two additional Fall-2011-pretrained CNNs combined with the five standard CNNs to form the seven-CNN ensemble.
- SIFT/Fisher-Vector competition entry for the 26.2% reference result.

## Fall 2009 ImageNet result

Although no figure or table is provided in the supplied text, the following experimental result should be reproduced as an additional table entry.

| Model | Dataset | Top-1 error | Top-5 error |
|---|---|---:|---:|
| CNN with sixth convolutional layer | ImageNet Fall 2009 | 67.4% | 40.9% |
| Prior published method [19] | ImageNet Fall 2009 | 78.1% | 60.9% |

**Data needed**

- ImageNet Fall 2009: 10,184 categories and approximately 8.9 million images.
- A deterministic 50/50 train/test split.

**Models needed**

- CNN with an additional sixth convolutional layer above the last pooling layer.
- The prior method from reference [19] for baseline replication.

---

# Baselines

## 1. Sparse coding [2]

- **Source:** Best ILSVRC-2010 competition approach reported by the paper; cited as reference [2].
- **Description:** An ensemble of six sparse-coding models trained on different features, with their prediction scores averaged.
- **Reported ILSVRC-2010 result:** 47.1% top-1 and 28.2% top-5 error.
- **Role:** Strongest competition baseline at the time of the ILSVRC-2010 results.

## 2. SIFT + Fisher Vectors, two-feature variant [24]

- **Source:** Published approach cited as reference [24].
- **Description:** Averages predictions from two classifiers trained on Fisher Vectors computed from two types of densely sampled image features.
- **Reported ILSVRC-2010 result:** 45.7% top-1 and 25.7% top-5 error.
- **Role:** Best published non-competition baseline cited for ILSVRC-2010.

## 3. SIFT + Fisher Vectors, ILSVRC-2012 competition entry [7]

- **Source:** Second-best ILSVRC-2012 competition entry, cited as reference [7].
- **Description:** Averages predictions from several classifiers trained on Fisher Vectors derived from different densely sampled feature types.
- **Reported ILSVRC-2012 result:** 26.2% top-5 test error.
- **Role:** Strongest external baseline in Table 2.

## 4. Prior ImageNet Fall 2009 method [19]

- **Source:** Previously published result cited as reference [19].
- **Description:** The prior state of the art on the 10,184-category Fall 2009 ImageNet dataset.
- **Reported result:** 78.1% top-1 and 60.9% top-5 error.
- **Role:** Baseline for the large-vocabulary ImageNet experiment.

## 5. Standard tanh neural network

- **Source:** Conventional CNN activation used by the paper as the direct comparison for ReLU.
- **Description:** A four-layer CNN with saturating tanh neurons instead of ReLUs.
- **Reported comparison:** Requires substantially more iterations to reach 25% training error on CIFAR-10; ReLU reaches the target approximately six times faster.

## 6. Logistic-sigmoid neural network

- **Source:** Conventional CNN activation.
- **Description:** The standard saturating sigmoid nonlinearity \(1/(1+e^{-x})\), discussed as slower to optimize than ReLU.
- **Role:** Conceptual activation baseline; no separate quantitative experiment is reported in the paper.

## 7. Single-GPU CNN

- **Source:** The paper’s own architecture trained without the two-GPU communication scheme.
- **Description:** A convolutional network with approximately half as many kernels in each convolutional layer, trained on one GPU.
- **Reported comparison:** The two-GPU network improves error by 1.7 percentage points top-1 and 1.2 points top-5 relative to the one-GPU version.

## 8. CNN without response normalization

- **Source:** The paper’s own architecture with local response normalization removed.
- **Description:** Four-layer CNN trained without the local response-normalization layer.
- **Reported CIFAR-10 result:** 13% test error without normalization.

## 9. CNN without overlapping pooling

- **Source:** The paper’s own architecture using standard non-overlapping max pooling.
- **Description:** Uses \(s=2,z=2\) instead of the model’s \(s=2,z=3\) overlapping pooling.
- **Reported comparison:** The full model improves error by 0.4 percentage points top-1 and 0.3 points top-5.

## 10. CNN without data augmentation

- **Source:** The paper’s own architecture without crop/reflection and PCA augmentation.
- **Description:** Trains directly on the fixed preprocessed ImageNet examples.
- **Reported effect:** Exhibits substantial overfitting and would require a much smaller network to achieve comparable generalization.

## 11. CNN without dropout

- **Source:** The paper’s own architecture with dropout removed.
- **Description:** Uses all hidden neurons during training without random masking.
- **Reported effect:** Exhibits substantial overfitting.

## 12. CNN with one convolutional layer removed

- **Source:** The paper’s own architecture.
- **Description:** Removes one of the convolutional layers and retrains the resulting shallower network.
- **Reported effect:** Every tested removal yields inferior performance; removing a middle convolutional layer causes roughly a 2-percentage-point loss in top-1 accuracy.

---

# Ablations

## 1. ReLU versus tanh nonlinearity

- **Dataset:** CIFAR-10.
- **Network:** Four-layer convolutional network.
- **Variants:**
  - ReLU: \(f(x)=\max(0,x)\).
  - tanh: \(f(x)=\tanh(x)\).
- **Training setup:**
  - Learning rates independently selected to maximize training speed.
  - No regularization.
- **Measurement:** Iterations required to reach 25% training error.
- **Result:** ReLU reaches the target about six times faster.

## 2. Two-GPU connectivity versus a smaller single-GPU network

- **Variant A:** Full network split across two GTX 580 GPUs with selected cross-GPU communication.
- **Variant B:** Network with half as many kernels per convolutional layer, trained on one GPU.
- **Measured changes for two-GPU architecture:**
  - Top-1 error reduced by 1.7 percentage points.
  - Top-5 error reduced by 1.2 percentage points.
- **Additional observation:** The two-GPU network takes slightly less time to train than the one-GPU network.

## 3. Local response normalization ablation

- **Variant A:** Full CNN with local response normalization.
- **Variant B:** Four-layer CNN without normalization.
- **Dataset:** CIFAR-10.
- **Results:**
  - Without normalization: 13% test error.
  - With normalization: 11% test error.
- **Full ImageNet effect:**
  - Top-1 error reduced by 1.4 percentage points.
  - Top-5 error reduced by 1.2 percentage points.

## 4. Overlapping-pooling ablation

- **Variant A:** Overlapping pooling with \(s=2,z=3\).
- **Variant B:** Non-overlapping pooling with \(s=2,z=2\), producing equivalent output dimensions.
- **Full ImageNet effect:**
  - Top-1 error reduced by 0.4 percentage points.
  - Top-5 error reduced by 0.3 percentage points.
- **Qualitative effect:** Overlapping-pooling models appear slightly less prone to overfitting.

## 5. Crop/reflection augmentation ablation

- **Variant A:** Random \(224\times224\) crops and horizontal reflections.
- **Variant B:** No crop/reflection augmentation.
- **Effective dataset-size multiplier:** 2048.
- **Effect:** Without augmentation, the network overfits substantially and would need to be reduced in size.

## 6. PCA intensity/color augmentation ablation

- **Variant A:** Training with PCA-based perturbations.
- **Variant B:** Training without PCA perturbations.
- **Measured effect:** PCA augmentation reduces top-1 error by more than 1 percentage point.

## 7. Dropout ablation

- **Variant A:** Dropout with \(p=0.5\) in the first two fully connected layers.
- **Variant B:** No dropout.
- **Effect:**
  - Without dropout, substantial overfitting occurs.
  - With dropout, convergence takes roughly twice as many iterations.

## 8. Convolution-depth ablation

- **Variant:** Remove any one of the five convolutional layers and retrain.
- **Observation:** Every removal is detrimental.
- **Middle-layer removal:** Approximately 2-percentage-point top-1 performance loss.
- **Purpose:** Demonstrates that depth is important, even though each convolutional layer contains at most about 1% of total parameters.

## 9. Single CNN versus CNN-ensemble ablations

- **1 CNN:** Single standard network.
- **5 CNNs:** Five standard CNNs with averaged predictions.
- **1 CNN\***: One CNN with a sixth convolutional layer, pretrained on ImageNet Fall 2011 and fine-tuned on ILSVRC-2012.
- **7 CNNs\***: Five standard CNNs plus two full-release-pretrained CNNs.
- **Effect:**
  - 1 CNN: 18.2% top-5 validation error.
  - 5 CNNs: 16.4% top-5 validation and test error.
  - 1 CNN\*: 16.6% top-5 validation error.
  - 7 CNNs\*: 15.4% top-5 validation and 15.3% top-5 test error.

## 10. Architecture scaling for large-vocabulary ImageNet

- **Variant A:** Standard five-convolution CNN.
- **Variant B:** CNN with an additional sixth convolutional layer above the last pooling layer.
- **Dataset:** ImageNet Fall 2009, 10,184 categories.
- **Result for Variant B:** 67.4% top-1 and 40.9% top-5 error.

---

# Datasets

## 1. ImageNet

- **Full dataset description:**
  - More than 15 million labeled, high-resolution images.
  - Roughly 22,000 categories.
  - Images collected from the web.
  - Labels produced by human annotators using Amazon Mechanical Turk.
- **Role:** Parent dataset; its ILSVRC subsets are the primary evaluation data, and the Fall 2011 release is also used for large-scale pretraining.
- **Standard preprocessing:**
  - Resize shorter side to 256 pixels.
  - Center-crop to \(256\times256\).
  - Subtract training-set mean activity per pixel.
  - Extract random \(224\times224\) training crops.

## 2. ILSVRC-2010

- **Source:** ImageNet Large-Scale Visual Recognition Challenge 2010 subset of ImageNet.
- **Classes:** 1,000.
- **Training split:** Approximately 1.2 million images.
- **Validation split:** Approximately 50,000 images.
- **Test split:** The paper states approximately 150,000 testing images for the ILSVRC setup.
- **Label availability:** Test labels are publicly available; this is why most experiments use ILSVRC-2010.
- **Usage:**
  - Main CNN training and evaluation.
  - Top-1/top-5 test comparisons in Table 1.
  - ReLU-versus-tanh comparison is reported on CIFAR-10, not ILSVRC.
  - Figure 4 qualitative test examples.
  - Nearest-neighbor retrieval from the training set using 4,096-dimensional hidden features.
  - Validation set for hyperparameter selection and learning-rate decisions.
- **Reported final results:** 37.5% top-1 and 17.0% top-5 test error.

## 3. ILSVRC-2012

- **Source:** ImageNet Large-Scale Visual Recognition Challenge 2012 subset of ImageNet.
- **Classes:** 1,000.
- **Training split:** Approximately 1.2 million images.
- **Validation split:** Approximately 50,000 images.
- **Test split:** Competition test set; exact count is not stated in the supplied text.
- **Label availability:** Test labels were unavailable to the authors when the paper was written, so only competition test results are reported.
- **Usage:**
  - Single-CNN training.
  - Five-CNN ensemble.
  - One-CNN and seven-CNN models pretrained on ImageNet Fall 2011.
  - Table 2 validation/test evaluation.
- **Reported results:**
  - 1 CNN: 40.7% top-1 and 18.2% top-5 validation error.
  - 5 CNNs: 38.1% top-1 and 16.4% top-5 validation error; 16.4% top-5 test error.
  - 1 CNN\*: 39.0% top-1 and 16.6% top-5 validation error.
  - 7 CNNs\*: 36.7% top-1 and 15.4% top-5 validation error; 15.3% top-5 test error.

## 4. ImageNet Fall 2011 release

- **Source:** Full ImageNet release published in Fall 2011.
- **Images:** Approximately 15 million.
- **Categories:** Approximately 22,000.
- **Split:** Used as the complete pretraining corpus; no separate pretraining/validation split is specified in the paper.
- **Usage:**
  - Pretraining a CNN with an added sixth convolutional layer to classify the full 22,000-category vocabulary.
  - Fine-tuning the pretrained model on ILSVRC-2012.
  - Producing the starred models in Table 2 and the seven-CNN competition ensemble.

## 5. ImageNet Fall 2009

- **Source:** Fall 2009 version of ImageNet.
- **Images:** Approximately 8.9 million.
- **Categories:** 10,184.
- **Split:** Half of the images for training and half for testing.
- **Established split:** None; the authors explicitly note that their random 50/50 split differs from those used by previous authors.
- **Usage:**
  - Evaluate a CNN with an additional sixth convolutional layer above the final pooling layer.
  - Compare against the prior published result of 78.1% top-1 and 60.9% top-5 error.
- **Reported result:** 67.4% top-1 and 40.9% top-5 error.

## 6. CIFAR-10

- **Source:** CIFAR-10 dataset, cited as reference [12].
- **Classes:** 10.
- **Split:** The paper does not explicitly state the train/test split for this experiment; the standard CIFAR-10 split is presumably 50,000 training and 10,000 test images.
- **Usage:**
  - Compare ReLU and tanh training speed in Figure 1.
  - Compare test error with and without local response normalization.
- **Reported measurements:**
  - ReLU reaches 25% training error approximately six times faster than tanh.
  - Four-layer CNN test error: 13% without normalization and 11% with normalization.

## 7. Datasets mentioned as context but not used in reported experiments

### MNIST

- **Source:** Cited as reference [4].
- **Classes/size:** Not specified in the paper.
- **Usage:** Contextual comparison only; no experiment is performed on MNIST.
- **Relevant stated result:** Current best error rate below 0.3%.

### NORB

- **Source:** Cited as reference [16].
- **Usage:** Mentioned as an example of an earlier small image dataset; no experiment is performed.

### Caltech-101 / Caltech-256

- **Source:** Caltech-101/256, cited as references [8,9].
- **Usage:** Mentioned as examples of earlier small datasets and prior work on local contrast normalization; no new experiment is performed in this paper.

### CIFAR-100

- **Source:** CIFAR-100, cited as reference [12].
- **Usage:** Mentioned as an earlier small image dataset; no experiment is performed.

### LabelMe

- **Source:** LabelMe, cited as reference [23].
- **Usage:** Mentioned as a large, fully segmented image dataset; no experiment is performed.

## Reproducibility-critical data preprocessing details

For every ImageNet experiment, reproduce the following exactly:

1. Compute per-channel mean pixel activity over the training set.
2. Resize each image so the shorter side is 256 pixels.
3. Center-crop to \(256\times256\).
4. Subtract the training-set channel means.
5. During training, extract a random \(224\times224\) crop.
6. Randomly apply a horizontal reflection.
7. Apply PCA color/intensity augmentation.
8. At test time, use the four corner and center \(224\times224\) crops and their horizontal reflections, giving ten predictions per image.