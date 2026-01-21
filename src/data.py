import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from typing import Tuple, List

# Define the function to load and prepare the MNIST dataset for binary classification
# of {0-4} vs. {5-9}. This function will return the training and test sets,
# with images normalized and labels relabeled accordingly.
def load_binary_mnist() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Loads and prepares the MNIST dataset for the {0-4} vs. {5-9} binary task.
    
    It filters the dataset, relabels {0-4} to 0 and {5-9} to 1, and normalizes
    the pixel values to the [0, 1] range.
    """
    # Load the full MNIST dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # --- CHANGED: Relabel for the {0-4} vs. {5-9} task ---
    y_train = np.where(y_train < 5, 0, 1) # Relabel {0-4} to 0, {5-9} to 1
    y_test = np.where(y_test < 5, 0, 1)

    # --- Preprocess the images ---
    # Normalize pixel values to be between 0 and 1
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Reshape images to be flat vectors and save them all in matrix form of shape (num_samples, 28*28)
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)
    
    # Reshape labels to be column vectors
    y_train = y_train.reshape(-1, 1).astype('float32')
    y_test = y_test.reshape(-1, 1).astype('float32')

    return (x_train, y_train), (x_test, y_test)

def _load_binary_cifar10() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Loads and prepares the CIFAR-10 dataset for a 'cat vs. dog' binary task.
    This is a more difficult task as it filters for only two classes.
    - Class 0: Cat (original class 3)
    - Class 1: Dog (original class 5)
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # --- Filter for cats (3) and dogs (5) ---
    train_mask = np.isin(y_train, [3, 5]).ravel()
    test_mask = np.isin(y_test, [3, 5]).ravel()
    
    x_train, y_train = x_train[train_mask], y_train[train_mask]
    x_test, y_test = x_test[test_mask], y_test[test_mask]
    
    # --- Relabel: cat (3) -> 0, dog (5) -> 1 ---
    y_train = np.where(y_train == 3, 0, 1)
    y_test = np.where(y_test == 3, 0, 1)

    # Normalize and flatten images
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)

    # Reshape labels to be column vectors
    y_train = y_train.reshape(-1, 1).astype('float32')
    y_test = y_test.reshape(-1, 1).astype('float32')

    return (x_train, y_train), (x_test, y_test)

def load_cifar10_bird_vs_car_grayscale() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Loads the CIFAR-10 dataset, filters for birds (class 2) and cars (class 1),
    converts images to grayscale, and prepares them for the pipeline.
    """
    # Load the full CIFAR-10 dataset from keras.datasets
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Define the classes to keep: 1 for automobile (car), 2 for bird
    class_1, class_2 = 1, 2

    # --- Filter for the two selected classes ---
    train_mask = np.isin(y_train, [class_1, class_2]).flatten()
    test_mask = np.isin(y_test, [class_1, class_2]).flatten()

    x_train, y_train = x_train[train_mask], y_train[train_mask]
    x_test, y_test = x_test[test_mask], y_test[test_mask]

    # --- Convert RGB images to Grayscale ---
    # The output shape will be (num_samples, 32, 32, 1)
    x_train = tf.image.rgb_to_grayscale(x_train)
    x_test = tf.image.rgb_to_grayscale(x_test)

    # --- Normalize and Flatten the images ---
    # Convert from TensorFlow tensor back to NumPy array for reshaping
    x_train = x_train.numpy().astype('float32') / 255.0
    x_test = x_test.numpy().astype('float32') / 255.0

    # Flatten from (N, 32, 32, 1) to (N, 1024)
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)

    # --- Relabel for Binary Classification (e.g., car=0, bird=1) ---
    y_train = np.where(y_train == class_1, 0, 1).astype('float32')
    y_test = np.where(y_test == class_1, 0, 1).astype('float32')
    
    # Reshape labels to be column vectors to match existing format
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)
    
    print(f"Loaded and preprocessed CIFAR-10 grayscale (Bird vs. Car).")
    print(f"Training samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}")
    
    return (x_train, y_train), (x_test, y_test)

def _load_binary_svhn() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Loads and prepares the SVHN dataset for the {0-4} vs. {5-9} binary task.
    """
    # Load SVHN 'cropped' version
    ds_train = tfds.load('svhn_cropped', split='train', as_supervised=True)
    ds_test = tfds.load('svhn_cropped', split='test', as_supervised=True)

    # Convert to NumPy arrays
    def ds_to_numpy(ds):
        images, labels = [], []
        for img, lbl in ds:
            images.append(img.numpy())
            labels.append(lbl.numpy())
        return np.array(images), np.array(labels).reshape(-1, 1)

    x_train, y_train = ds_to_numpy(ds_train)
    x_test, y_test = ds_to_numpy(ds_test)

    # Binarize labels: {0-4} -> 0, {5-9} -> 1
    y_train = np.where(y_train < 5, 0, 1)
    y_test = np.where(y_test < 5, 0, 1)

    # Normalize and flatten images
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)

    # Ensure labels are float32
    y_train = y_train.astype('float32')
    y_test = y_test.astype('float32')

    return (x_train, y_train), (x_test, y_test)


def load_dataset(name: str) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Loads and prepares a binary dataset by name.

    Args:
        name (str): The name of the dataset. One of ['mnist', 'cifar10', 'svhn'].

    Returns:
        A tuple containing the training and test sets.
    """
    if name == 'mnist':
        return load_binary_mnist()
    elif name == 'cifar10':
        return _load_binary_cifar10()
    elif name == 'cifar10_bird_vs_car':
        return load_cifar10_bird_vs_car_grayscale()
    elif name == 'svhn':
        return _load_binary_svhn()
    else:
        raise ValueError(f"Unknown dataset: {name}. Supported datasets are 'mnist', 'cifar10', 'svhn'.")