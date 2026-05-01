🚀 DMD-Based Time Series Learning Framework

Dynamic Mode Decomposition (DMD) based framework for time-series modeling, prediction, and classification using PCA and Neural Networks.

📌 Overview
This project presents a unified pipeline that combines:
Principal Component Analysis (PCA) for dimensionality reduction
Dynamic Mode Decomposition (DMD / EDMD) for dynamic feature extraction
Neural Networks (MLP, CNN, LSTM) for learning and prediction

The framework is evaluated on two different domains:

✈️ Turbofan Engine Dataset (NASA C-MAPSS) → Remaining Useful Life (RUL) prediction (Regression)
🌊 Flow Dynamics Dataset → Laminar vs Turbulent classification (Classification)
🎯 Objectives
Capture temporal system dynamics using DMD
Improve prediction accuracy using physics-inspired features
Demonstrate cross-domain applicability of DMD
Compare optimization strategies (Adam vs SGD)

📁 Datasets
✈️ Turbofan Dataset (C-MAPSS)
~100 engines (FD001 subset)
21 sensor readings + 3 operational settings
Each engine runs until failure
Target: Remaining Useful Life (RUL)

🌊 Flow Dynamics Dataset
10,000 samples
Features: velocity (u, v), pressure (p), derivatives (dudx, dvdt, etc.)
Labels: laminar / turbulent
Balanced dataset (50%-50%)

🛠️ Tech Stack
Python
NumPy, Pandas
Scikit-learn
TensorFlow / Keras
Matplotlib

⚙️ Methodology
🔹 1. Preprocessing
Removed low-variance features
Standardized data using StandardScaler
Label encoding for classification task

🔹 2. PCA (Dimensionality Reduction)
Reduced feature space
~90% variance retained
Improved computational efficiency

🔹 3. Windowing
Time-series split into overlapping windows
Ensures continuity for DMD analysis
Converts sequences into fixed-size inputs

🔹 4. Dynamic Mode Decomposition (DMD)
DMD models system evolution:
X2​≈AX1​
Extracts eigenvalues representing system dynamics
Captures temporal behavior of degradation

🔹 5. Feature Extraction
From DMD:
Real(λ), Imag(λ), |λ|
Mean(|λ|), Std(|λ|)
➡️ Total: 17 features per window

🔹 6. Extended DMD (EDMD)
Adds nonlinear transformations:
x,x2,sin(x),cos(x)
Improves representation of nonlinear systems

🔹 7. Models
🔸 Regression (Turbofan)
MLP (Multi-layer Perceptron)
Architecture: 128 → 64 → 32 → 1
🔸 Classification (Flow Dataset)
CNN
LSTM
CNN + LSTM

🔹 8. Optimization
Adam Optimizer
Adaptive learning rate
Faster convergence
SGD (Probabilistic Gradient)
Mini-batch updates
Momentum + Nesterov

📈 Key Insights
DMD effectively captures system dynamics in time-series data
PCA improves performance by reducing noise and redundancy
Adam optimizer outperforms SGD due to adaptive learning
EDMD enhances nonlinear representation but may increase complexity
Framework works across both regression and classification tasks

🏁 Conclusion
Dynamic Mode Decomposition provides a powerful and interpretable feature extraction framework 
for time-series learning, improving performance across different domains such as predictive maintenance and fluid dynamics classification.
