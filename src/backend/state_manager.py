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
    """ """
    return _dataset_X, _dataset_y


def set_dataset(X: np.ndarray, y: np.ndarray) -> None:
    """

    :param X: np.ndarray:
    :param y: np.ndarray:
    :param X: np.ndarray: 
    :param y: np.ndarray: 

    """
    global _dataset_X, _dataset_y, _sample_queue, _current_epoch
    _dataset_X = X
    _dataset_y = y
    _sample_queue = []
    _current_epoch = 0


def get_val_dataset() -> tuple[np.ndarray | None, np.ndarray | None]:
    return _val_X, _val_y


def set_val_dataset(X: np.ndarray, y: np.ndarray) -> None:
    global _val_X, _val_y
    _val_X = X
    _val_y = y


def next_sample_index() -> tuple[int, int, bool]:
    """


    :returns: Samples are drawn *without replacement*.  When the queue is exhausted
    a new epoch begins (queue is reshuffled).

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
    """ """
    return _current_epoch


def samples_remaining() -> int:
    """ """
    return len(_sample_queue)


def get_mlp():
    """ """
    return mlp_instance

def set_mlp(new_mlp):
    """

    :param new_mlp: 

    """
    global mlp_instance
    mlp_instance = new_mlp