"""
HMM Classifier Module
======================
Hidden Markov Model classifier using the one-model-per-class approach.
Each activity (standing, walking, running) gets its own GaussianHMM,
trained with the EM (Baum-Welch) algorithm.

Classification is done by evaluating the log-likelihood of a new
sequence against all models and selecting the class with the highest score.
"""

import numpy as np
import warnings
from typing import Dict, List, Tuple, Optional
from hmmlearn.hmm import GaussianHMM
import joblib
from pathlib import Path


class ActivityHMMClassifier:
    """
    Activity classifier using one GaussianHMM per activity class.
    
    The classifier trains a separate Hidden Markov Model for each activity.
    During prediction, a sequence is scored against all models and the
    class with the highest log-likelihood is selected.
    
    Attributes:
        n_hidden_states: Number of hidden states per HMM.
        n_iter: Maximum number of EM iterations.
        covariance_type: Type of covariance matrix ('full', 'diag', 'tied', 'spherical').
        n_restarts: Number of random restarts to find best model.
        models: Dictionary mapping activity labels to trained GaussianHMM models.
    """
    
    def __init__(self, 
                 n_hidden_states: int = 4,
                 n_iter: int = 100,
                 covariance_type: str = 'full',
                 n_restarts: int = 5,
                 random_state: int = 42):
        """
        Initialize the classifier.
        
        Args:
            n_hidden_states: Number of hidden states per HMM.
            n_iter: Max EM iterations per restart.
            covariance_type: Covariance type for Gaussian emissions.
            n_restarts: Number of random initialization restarts.
            random_state: Base random seed for reproducibility.
        """
        self.n_hidden_states = n_hidden_states
        self.n_iter = n_iter
        self.covariance_type = covariance_type
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.models: Dict[str, GaussianHMM] = {}
        self.training_scores: Dict[str, float] = {}
    
    def _train_single_model(self, 
                            sequences: List[np.ndarray],
                            label: str) -> GaussianHMM:
        """
        Train a single HMM for one activity class with multiple restarts.
        
        Args:
            sequences: List of observation sequences for this class.
            label: Activity label (for logging).
            
        Returns:
            Best GaussianHMM model (highest training log-likelihood).
        """
        # Concatenate sequences and compute lengths
        X = np.concatenate(sequences)
        lengths = [len(seq) for seq in sequences]
        
        best_model = None
        best_score = -np.inf
        
        for restart in range(self.n_restarts):
            seed = self.random_state + restart
            model = GaussianHMM(
                n_components=self.n_hidden_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=seed,
                verbose=False
            )
            
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X, lengths)
                
                score = model.score(X, lengths)
                if score > best_score:
                    best_score = score
                    best_model = model
                    
            except Exception as e:
                print(f"    Restart {restart + 1}/{self.n_restarts} failed for "
                      f"{label}: {e}")
                continue
        
        if best_model is None:
            raise RuntimeError(f"All restarts failed for activity '{label}'")
        
        return best_model
    
    def fit(self, sequences_by_class: Dict[str, List[np.ndarray]]) -> None:
        """
        Train one HMM per activity class.
        
        Args:
            sequences_by_class: Dictionary mapping activity labels to lists
                               of observation sequences.
        """
        print("\n" + "=" * 60)
        print("TRAINING HMM CLASSIFIER")
        print(f"  Hidden states: {self.n_hidden_states}")
        print(f"  Covariance:    {self.covariance_type}")
        print(f"  Max EM iters:  {self.n_iter}")
        print(f"  Restarts:      {self.n_restarts}")
        print("=" * 60)
        
        for label, sequences in sequences_by_class.items():
            total_samples = sum(len(s) for s in sequences)
            print(f"\n  Training '{label}' model...")
            print(f"    Sequences: {len(sequences)}, "
                  f"Total samples: {total_samples}")
            
            model = self._train_single_model(sequences, label)
            self.models[label] = model
            
            # Compute training score
            X = np.concatenate(sequences)
            lengths = [len(s) for s in sequences]
            score = model.score(X, lengths)
            self.training_scores[label] = score
            
            print(f"    Training log-likelihood: {score:.2f}")
            print(f"    Converged: {model.monitor_.converged}")
        
        print("\n  Training complete!")
        print("=" * 60)
    
    def predict(self, sequence: np.ndarray) -> str:
        """
        Classify a single sequence by highest log-likelihood.
        
        Args:
            sequence: Observation sequence of shape (n_samples, n_features).
            
        Returns:
            Predicted activity label.
        """
        if not self.models:
            raise RuntimeError("Classifier has not been trained yet.")
        
        scores = self.score_all(sequence)
        return max(scores, key=scores.get)
    
    def score_all(self, sequence: np.ndarray) -> Dict[str, float]:
        """
        Compute log-likelihood scores for a sequence against all models.
        
        Args:
            sequence: Observation sequence of shape (n_samples, n_features).
            
        Returns:
            Dictionary mapping activity labels to log-likelihood scores.
        """
        scores = {}
        for label, model in self.models.items():
            try:
                scores[label] = model.score(sequence)
            except Exception:
                scores[label] = -np.inf
        return scores
    
    def predict_batch(self, 
                      sequences: List[np.ndarray]
                      ) -> List[str]:
        """
        Classify multiple sequences.
        
        Args:
            sequences: List of observation sequences.
            
        Returns:
            List of predicted activity labels.
        """
        return [self.predict(seq) for seq in sequences]
    
    def predict_with_scores(self, 
                            sequence: np.ndarray
                            ) -> Tuple[str, Dict[str, float]]:
        """
        Classify a sequence and return all scores.
        
        Args:
            sequence: Observation sequence.
            
        Returns:
            Tuple of (predicted_label, scores_dict).
        """
        scores = self.score_all(sequence)
        prediction = max(scores, key=scores.get)
        return prediction, scores
    
    def save(self, path: str) -> None:
        """
        Save the trained classifier to disk.
        
        Args:
            path: Directory path to save the model files.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save each model separately
        for label, model in self.models.items():
            model_path = path / f"hmm_{label}.pkl"
            joblib.dump(model, model_path)
        
        # Save metadata
        metadata = {
            'n_hidden_states': self.n_hidden_states,
            'n_iter': self.n_iter,
            'covariance_type': self.covariance_type,
            'n_restarts': self.n_restarts,
            'random_state': self.random_state,
            'labels': list(self.models.keys()),
            'training_scores': self.training_scores
        }
        joblib.dump(metadata, path / 'metadata.pkl')
        print(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'ActivityHMMClassifier':
        """
        Load a trained classifier from disk.
        
        Args:
            path: Directory path containing saved model files.
            
        Returns:
            Loaded ActivityHMMClassifier instance.
        """
        path = Path(path)
        metadata = joblib.load(path / 'metadata.pkl')
        
        classifier = cls(
            n_hidden_states=metadata['n_hidden_states'],
            n_iter=metadata['n_iter'],
            covariance_type=metadata['covariance_type'],
            n_restarts=metadata['n_restarts'],
            random_state=metadata['random_state']
        )
        
        for label in metadata['labels']:
            model_path = path / f"hmm_{label}.pkl"
            classifier.models[label] = joblib.load(model_path)
        
        classifier.training_scores = metadata.get('training_scores', {})
        print(f"Model loaded from {path}")
        return classifier
