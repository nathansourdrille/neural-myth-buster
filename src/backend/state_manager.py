"""
state_manager.py - Manager of the shared MultiLayerPerceptron instance between
the backend and the dash interface.
"""

import numpy as np
from src.backend.nn_core import MultiLayerPerceptron

mlp_instance: MultiLayerPerceptron | None = None

# ---------------------------------------------------------------------------
# Dataset storage (moons or other 2-D datasets)
# ---------------------------------------------------------------------------
_dataset_X: np.ndarray | None = None
_dataset_y: np.ndarray | None = None
_val_X: np.ndarray | None = None
_val_y: np.ndarray | None = None
_sample_queue: list[int] = []   # shuffled indices; pop from front
_current_epoch: int = 0


def get_dataset() -> tuple[np.ndarray | None, np.ndarray | None]:
    """Retrieve the current training dataset.
    
    Returns a tuple of (X_train, y_train). Both are None if no dataset is set.
    """
    return _dataset_X, _dataset_y


def set_dataset(X: np.ndarray, y: np.ndarray) -> None:
    """Set the training dataset and reset the epoch state.
    
    This function stores the features (X) and labels (y), clears the sample queue,
    and resets the current epoch counter to 0.
    
    :param X: Features of the training dataset.
    :param y: Labels of the training dataset.
    """
    global _dataset_X, _dataset_y, _sample_queue, _current_epoch
    _dataset_X = X
    _dataset_y = y
    _sample_queue = []
    _current_epoch = 0


def get_val_dataset() -> tuple[np.ndarray | None, np.ndarray | None]:
    """Retrieve the current validation dataset.
    
    Returns a tuple of (X_val, y_val). Both are None if no validation dataset is set.
    """
    return _val_X, _val_y


def set_val_dataset(X: np.ndarray, y: np.ndarray) -> None:
    """Set the validation dataset.
    
    :param X: Features of the validation dataset.
    :param y: Labels of the validation dataset.
    """
    global _val_X, _val_y
    _val_X = X
    _val_y = y


def next_sample_index() -> tuple[int, int, bool]:
    """Get the index of the next sample to use for training.

    Samples are drawn *without replacement*. When the sample queue is exhausted,
    a new epoch begins and the queue is reshuffled.

    :returns: A tuple containing:
              - The index of the next sample.
              - The current epoch number.
              - A boolean indicating if a new epoch just started.
    """
    global _sample_queue, _current_epoch
    if _dataset_X is None:
        raise ValueError("No dataset available.")

    new_epoch = False
    if not _sample_queue:
        _sample_queue = np.random.permutation(len(_dataset_X)).tolist()
        _current_epoch += 1
        new_epoch = True

    idx = _sample_queue.pop(0)
    return idx, _current_epoch, new_epoch


def get_current_epoch() -> int:
    """Get the current epoch number.
    
    :returns: The current epoch number as an integer.
    """
    return _current_epoch


def samples_remaining() -> int:
    """Get the number of samples remaining in the current epoch queue.
    
    :returns: Number of samples left.
    """
    return len(_sample_queue)


def get_mlp():
    """Retrieve the global MultiLayerPerceptron instance.
    
    :returns: The MultiLayerPerceptron object, or None if not initialized.
    """
    return mlp_instance

def set_mlp(new_mlp):
    """Update the global MultiLayerPerceptron instance.

    :param new_mlp: The new MultiLayerPerceptron object to set.
    """
    global mlp_instance
    mlp_instance = new_mlp