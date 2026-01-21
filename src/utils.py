from pathlib import Path
from typing import Any
import pickle
# import pickle ## pickle is used for serializing and deserializing Python objects
# serializing means converting a Python object into a byte stream, and deserializing means converting a byte stream back into a Python object


def deserialize(path: Path) -> Any:
    """
        Deserializes and loads a Python object from a file using pickle.

    Args:
        path (Path): The file path to load the object from.

    Returns:
        Any: The deserialized Python object.
    """
    with open(path, 'rb') as f:
        entity = pickle.load(f)
    return entity


def serialize(entity: Any, path: Path, overwrite: bool = False) -> None:
    """
        Serializes and saves a Python object to a file using pickle.

    Args:
        entity (Any): The Python object to be saved.
        path (Path): The file path where the object will be saved.
        overwrite (bool, optional): If True, overwrites the file if it
                                    already exists. Defaults to False.

    Raises:
        FileExistsError: If the file at the given path already exists and
                         overwrite is set to False.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f"File at {path} already exists. Set overwrite=True to replace it.")
    
    # Ensure the parent directory exists.
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'wb') as f:
        pickle.dump(entity, f)