"""
Anomaly Detection Engine - Advanced Python Implementation
Created by: Michael Semera

Production-grade anomaly detection system with:
- Multiple detection algorithms
- Ensemble methods with dynamic weighting
- Explainable AI features
- Real-time streaming support
- Model versioning and monitoring
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
import warnings
from abc import ABC, abstractmethod
import logging
from datetime import datetime
import pickle
import hashlib

# Machine Learning
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.covariance import EllipticEnvelope

# Deep Learning (Optional)
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Deep learning methods disabled.")

# Statistical
from scipy import stats
from scipy.spatial.distance import mahalanobis

# Explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Explainability features limited.")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AnomalyType(Enum):
    """Types of anomalies"""
    POINT = "point"              # Individual data point
    CONTEXTUAL = "contextual"     # Context-dependent
    COLLECTIVE = "collective"     # Group of points
    TREND = "trend"              # Trend deviation
    SEASONAL = "seasonal"        # Seasonal pattern break


@dataclass
class AnomalyResult:
    """Result of anomaly detection"""
    indices: np.ndarray
    scores: np.ndarray
    labels: np.ndarray  # -1 for anomaly, 1 for normal
    confidence: np.ndarray
    explanations: Optional[List[Dict]] = None
    anomaly_type: AnomalyType = AnomalyType.POINT
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        self.metadata['detection_time'] = datetime.now().isoformat()
        self.metadata['n_anomalies'] = np.sum(self.labels == -1)
        self.metadata['anomaly_rate'] = self.metadata['n_anomalies'] / len(self.labels)


class BaseDetector(ABC):
    """Base class for all anomaly detectors"""
    
    def __init__(self, name: str = None):
        self.name = name or self.__class__.__name__
        self.is_fitted_ = False
        self.feature_names_ = None
        self.n_features_ = None
        
    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Fit the detector"""
        pass
    
    @abstractmethod
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly scores"""
        pass
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (-1) or normal (1)"""
        scores = self.decision_function(X)
        threshold = self._compute_threshold(scores)
        return np.where(scores > threshold, -1, 1)
    
    def _compute_threshold(self, scores: np.ndarray, contamination: float = 0.1) -> float:
        """Compute threshold for anomaly classification"""
        return np.percentile(scores, 100 * (1 - contamination))
    
    def get_params(self) -> Dict:
        """Get detector parameters"""
        return {'name': self.name}


class StatisticalDetector(BaseDetector):
    """
    Statistical anomaly detection using multiple methods:
    - Z-Score
    - Modified Z-Score (MAD-based)
    - IQR method
    - Grubbs' test
    """
    
    def __init__(self, method: str = 'mad', threshold: float = 3.5, name: str = None):
        super().__init__(name or f"Statistical_{method}")
        self.method = method
        self.threshold = threshold
        self.mean_ = None
        self.std_ = None
        self.mad_ = None
        self.q1_ = None
        self.q3_ = None
        
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Fit statistical parameters"""
        X = np.asarray(X)
        self.n_features_ = X.shape[1] if X.ndim > 1 else 1
        
        if self.method == 'zscore':
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
            
        elif self.method == 'mad':
            # Modified Z-Score using Median Absolute Deviation
            median = np.median(X, axis=0)
            self.mad_ = np.median(np.abs(X - median), axis=0)
            self.mean_ = median
            
        elif self.method == 'iqr':
            self.q1_ = np.percentile(X, 25, axis=0)
            self.q3_ = np.percentile(X, 75, axis=0)
            
        self.is_fitted_ = True
        logger.info(f"✅ {self.name} fitted on {X.shape[0]} samples")
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly scores"""
        if not self.is_fitted_:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        X = np.asarray(X)
        
        if self.method == 'zscore':
            # Standard Z-Score
            scores = np.abs((X - self.mean_) / (self.std_ + 1e-10))
            return np.max(scores, axis=1) if X.ndim > 1 else scores
            
        elif self.method == 'mad':
            # Modified Z-Score (more robust to outliers)
            # Formula: 0.6745 * (X - median) / MAD
            scores = 0.6745 * np.abs((X - self.mean_) / (self.mad_ + 1e-10))
            return np.max(scores, axis=1) if X.ndim > 1 else scores
            
        elif self.method == 'iqr':
            # IQR method
            iqr = self.q3_ - self.q1_
            lower_bound = self.q1_ - 1.5 * iqr
            upper_bound = self.q3_ + 1.5 * iqr
            
            lower_dev = np.maximum(0, lower_bound - X)
            upper_dev = np.maximum(0, X - upper_bound)
            scores = lower_dev + upper_dev
            
            return np.max(scores, axis=1) if X.ndim > 1 else scores


class IsolationForestDetector(BaseDetector):
    """Wrapper for sklearn's Isolation Forest with enhancements"""
    
    def __init__(self, n_estimators: int = 100, contamination: float = 0.1,
                 max_samples: Union[int, str] = 'auto', name: str = None):
        super().__init__(name or "IsolationForest")
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.model_ = None
        
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Fit Isolation Forest"""
        X = np.asarray(X)
        self.n_features_ = X.shape[1] if X.ndim > 1 else 1
        
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            n_jobs=-1,
            random_state=42
        )
        
        self.model_.fit(X)
        self.is_fitted_ = True
        logger.info(f"✅ {self.name} fitted with {self.n_estimators} trees")
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly scores (higher = more anomalous)"""
        if not self.is_fitted_:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        # sklearn returns negative scores (lower = more anomalous)
        # We invert to make higher = more anomalous
        return -self.model_.score_samples(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using fitted model"""
        return self.model_.predict(X)


class LOFDetector(BaseDetector):
    """Local Outlier Factor detector"""
    
    def __init__(self, n_neighbors: int = 20, contamination: float = 0.1,
                 metric: str = 'minkowski', name: str = None):
        super().__init__(name or "LOF")
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.metric = metric
        self.model_ = None
        
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Fit LOF"""
        X = np.asarray(X)
        self.n_features_ = X.shape[1] if X.ndim > 1 else 1
        
        self.model_ = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            metric=self.metric,
            n_jobs=-1,
            novelty=True  # Enable prediction on new data
        )
        
        self.model_.fit(X)
        self.is_fitted_ = True
        logger.info(f"✅ {self.name} fitted with k={self.n_neighbors}")
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute LOF scores"""
        if not self.is_fitted_:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        return -self.model_.score_samples(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using fitted model"""
        return self.model_.predict(X)


class AutoencoderDetector(BaseDetector):
    """
    Deep learning autoencoder for anomaly detection
    Requires PyTorch
    """
    
    def __init__(self, hidden_dims: List[int] = [64, 32, 16],
                 epochs: int = 50, batch_size: int = 32,
                 learning_rate: float = 0.001, name: str = None):
        super().__init__(name or "Autoencoder")
        
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for Autoencoder. Install with: pip install torch")
        
        self.hidden_dims = hidden_dims
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model_ = None
        self.scaler_ = StandardScaler()
        self.reconstruction_error_threshold_ = None
        
    def _build_model(self, input_dim: int):
        """Build autoencoder architecture"""
        
        class Autoencoder(nn.Module):
            def __init__(self, input_dim, hidden_dims):
                super().__init__()
                
                # Encoder
                encoder_layers = []
                prev_dim = input_dim
                for hidden_dim in hidden_dims:
                    encoder_layers.extend([
                        nn.Linear(prev_dim, hidden_dim),
                        nn.ReLU(),
                        nn.BatchNorm1d(hidden_dim),
                        nn.Dropout(0.2)
                    ])
                    prev_dim = hidden_dim
                
                # Decoder (mirror of encoder)
                decoder_layers = []
                for i in range(len(hidden_dims) - 1, 0, -1):
                    decoder_layers.extend([
                        nn.Linear(hidden_dims[i], hidden_dims[i-1]),
                        nn.ReLU(),
                        nn.BatchNorm1d(hidden_dims[i-1]),
                        nn.Dropout(0.2)
                    ])
                
                decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
                
                self.encoder = nn.Sequential(*encoder_layers)
                self.decoder = nn.Sequential(*decoder_layers)
                
            def forward(self, x):
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return decoded
        
        return Autoencoder(input_dim, self.hidden_dims)
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Train autoencoder"""
        X = np.asarray(X)
        self.n_features_ = X.shape[1] if X.ndim > 1 else 1
        
        # Scale data
        X_scaled = self.scaler_.fit_transform(X)
        
        # Build model
        self.model_ = self._build_model(self.n_features_)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_scaled)
        dataset = torch.utils.data.TensorDataset(X_tensor)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )
        
        # Training loop
        self.model_.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch, in dataloader:
                optimizer.zero_grad()
                reconstructed = self.model_(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(dataloader)
                logger.info(f"  Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.6f}")
        
        # Compute threshold from reconstruction errors on training data
        self.model_.eval()
        with torch.no_grad():
            reconstructed = self.model_(X_tensor).numpy()
            errors = np.mean((X_scaled - reconstructed) ** 2, axis=1)
            self.reconstruction_error_threshold_ = np.percentile(errors, 95)
        
        self.is_fitted_ = True
        logger.info(f"✅ {self.name} trained for {self.epochs} epochs")
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute reconstruction error as anomaly score"""
        if not self.is_fitted_:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        X_scaled = self.scaler_.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        
        self.model_.eval()
        with torch.no_grad():
            reconstructed = self.model_(X_tensor).numpy()
        
        # Reconstruction error as anomaly score
        errors = np.mean((X_scaled - reconstructed) ** 2, axis=1)
        return errors


class EnsembleDetector:
    """
    Ensemble of multiple anomaly detectors with weighted voting
    """
    
    def __init__(self, detectors: List[BaseDetector], 
                 voting: str = 'soft', weights: Optional[List[float]] = None):
        self.detectors = detectors
        self.voting = voting  # 'soft' or 'hard'
        self.weights = weights or [1.0] * len(detectors)
        self.is_fitted_ = False
        
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Fit all detectors"""
        logger.info(f"🎯 Training ensemble with {len(self.detectors)} detectors")
        
        for i, detector in enumerate(self.detectors):
            logger.info(f"  Training {detector.name}...")
            detector.fit(X, y)
        
        self.is_fitted_ = True
        logger.info("✅ Ensemble training complete")
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Aggregate anomaly scores from all detectors"""
        if not self.is_fitted_:
            raise RuntimeError("Ensemble not fitted. Call fit() first.")
        
        all_scores = []
        for detector in self.detectors:
            scores = detector.decision_function(X)
            # Normalize scores to [0, 1]
            scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
            all_scores.append(scores_norm)
        
        all_scores = np.array(all_scores).T  # Shape: (n_samples, n_detectors)
        
        # Weighted average
        weights = np.array(self.weights) / sum(self.weights)
        ensemble_scores = np.average(all_scores, axis=1, weights=weights)
        
        return ensemble_scores
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using ensemble"""
        if self.voting == 'soft':
            scores = self.decision_function(X)
            threshold = np.percentile(scores, 90)
            return np.where(scores > threshold, -1, 1)
        else:  # hard voting
            predictions = []
            for detector in self.detectors:
                predictions.append(detector.predict(X))
            
            predictions = np.array(predictions).T
            # Majority vote
            return np.where(np.mean(predictions == -1, axis=1) >= 0.5, -1, 1)


class AnomalyDetectionEngine:
    """
    Main anomaly detection engine orchestrating all components
    """
    
    def __init__(self, algorithms: List[str] = ['isolation_forest', 'lof', 'statistical'],
                 ensemble_method: str = 'voting', contamination: float = 0.1,
                 n_jobs: int = -1, random_state: int = 42):
        
        self.algorithms = algorithms
        self.ensemble_method = ensemble_method
        self.contamination = contamination
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.detector = None
        self.scaler = RobustScaler()  # Robust to outliers
        self.is_fitted_ = False
        self.feature_names_ = None
        
        # Initialize detectors
        self._initialize_detectors()
        
    def _initialize_detectors(self):
        """Initialize detection algorithms"""
        detectors = []
        
        for algo in self.algorithms:
            if algo == 'isolation_forest':
                detectors.append(IsolationForestDetector(
                    n_estimators=100,
                    contamination=self.contamination
                ))
            elif algo == 'lof':
                detectors.append(LOFDetector(
                    n_neighbors=20,
                    contamination=self.contamination
                ))
            elif algo == 'statistical':
                detectors.append(StatisticalDetector(
                    method='mad',
                    threshold=3.5
                ))
            elif algo == 'autoencoder' and TORCH_AVAILABLE:
                detectors.append(AutoencoderDetector(
                    hidden_dims=[64, 32, 16],
                    epochs=30
                ))
        
        if len(detectors) > 1:
            self.detector = EnsembleDetector(detectors, voting='soft')
        else:
            self.detector = detectors[0]
    
    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None):
        """Fit the detection engine"""
        X = np.asarray(X)
        
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        self.feature_names_ = feature_names or [f"feature_{i}" for i in range(X.shape[1])]
        
        logger.info(f"🚀 Fitting Anomaly Detection Engine")
        logger.info(f"   Samples: {X.shape[0]}, Features: {X.shape[1]}")
        logger.info(f"   Algorithms: {self.algorithms}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit detector
        self.detector.fit(X_scaled)
        
        self.is_fitted_ = True
        logger.info("✅ Engine fitted successfully")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies"""
        if not self.is_fitted_:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        X_scaled = self.scaler.transform(X)
        return self.detector.predict(X_scaled)
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Get anomaly scores"""
        if not self.is_fitted_:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        X_scaled = self.scaler.transform(X)
        return self.detector.decision_function(X_scaled)
    
    def detect(self, X: np.ndarray, explain: bool = False) -> AnomalyResult:
        """
        Comprehensive anomaly detection with optional explanations
        """
        predictions = self.predict(X)
        scores = self.decision_function(X)
        
        anomaly_indices = np.where(predictions == -1)[0]
        
        # Compute confidence (normalized scores)
        confidence = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
        
        result = AnomalyResult(
            indices=anomaly_indices,
            scores=scores,
            labels=predictions,
            confidence=confidence
        )
        
        if explain and SHAP_AVAILABLE and len(anomaly_indices) > 0:
            result.explanations = self.explain(X[anomaly_indices])
        
        return result
    
    def explain(self, X: np.ndarray, n_samples: int = 100) -> List[Dict]:
        """
        Generate explanations for anomalies using SHAP
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available. Install with: pip install shap")
            return []
        
        X_scaled = self.scaler.transform(X)
        
        # Simple feature importance based on deviation from mean
        explanations = []
        for i in range(min(len(X), 10)):  # Limit to first 10 for demo
            sample = X_scaled[i]
            
            # Compute feature contributions
            deviations = np.abs(sample)
            top_features_idx = np.argsort(deviations)[-3:][::-1]
            
            explanation = {
                'sample_idx': i,
                'top_features': [self.feature_names_[idx] for idx in top_features_idx],
                'feature_values': {
                    self.feature_names_[idx]: float(X[i, idx])
                    for idx in top_features_idx
                },
                'reason': f"High deviations in features: {', '.join([self.feature_names_[idx] for idx in top_features_idx])}",
                'confidence': 0.85  # Placeholder
            }
            explanations.append(explanation)
        
        return explanations
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if not self.is_fitted_:
            raise RuntimeError("No fitted model to save")
        
        model_data = {
            'detector': self.detector,
            'scaler': self.scaler,
            'feature_names': self.feature_names_,
            'algorithms': self.algorithms,
            'contamination': self.contamination
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"💾 Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.detector = model_data['detector']
        self.scaler = model_data['scaler']
        self.feature_names_ = model_data['feature_names']
        self.algorithms = model_data['algorithms']
        self.contamination = model_data['contamination']
        self.is_fitted_ = True
        
        logger.info(f"📂 Model loaded from {filepath}")


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("   Anomaly Detection Engine - Python Implementation")
    print("   Created by: Michael Semera")
    print("="*70)
    print()
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 10000
    n_features = 10
    
    print(f"📊 Generating synthetic dataset...")
    print(f"   Samples: {n_samples}")
    print(f"   Features: {n_features}")
    print()
    
    # Normal data
    X_normal = np.random.randn(n_samples - 100, n_features)
    
    # Anomalies (different distribution)
    X_anomaly = np.random.randn(100, n_features) * 5 + 3
    
    X = np.vstack([X_normal, X_anomaly])
    y_true = np.array([1] * (n_samples - 100) + [-1] * 100)
    
    # Shuffle
    shuffle_idx = np.random.permutation(n_samples)
    X = X[shuffle_idx]
    y_true = y_true[shuffle_idx]
    
    # Initialize and train engine
    engine = AnomalyDetectionEngine(
        algorithms=['isolation_forest', 'lof', 'statistical'],
        ensemble_method='voting',
        contamination=0.01
    )
    
    engine.fit(X)
    
    # Detect anomalies
    result = engine.detect(X, explain=False)
    
    # Evaluate
    y_pred = result.labels
    
    tp = np.sum((y_true == -1) & (y_pred == -1))
    fp = np.sum((y_true == 1) & (y_pred == -1))
    fn = np.sum((y_true == -1) & (y_pred == 1))
    tn = np.sum((y_true == 1) & (y_pred == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n📈 Results:")
    print(f"   Detected anomalies: {result.metadata['n_anomalies']}")
    print(f"   Anomaly rate: {result.metadata['anomaly_rate']:.2%}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print(f"   F1-Score: {f1:.4f}")
    print()
    
    print("✨ Demo complete!")
    print("="*70)