import tensorflow as tf
import numpy as np
from typing import List, Tuple

class Network(tf.Module):
    """
    An abstract base class for neural network models in our library.

    This class provides a common interface for all network models, including
    methods for forward passes and calculating the KL divergence, which is a

    core component of the PAC-Bayes bound. It is designed to be subclassed
    by specific model architectures like LinearModel or FullyConnectedNetwork or whatever.
    """
    def __init__(self, name: str = None):
        """Initializes the network module."""
        super().__init__(name=name)

    def forward(self, x: tf.Tensor, use_posterior: bool = False, training: bool = False) -> tf.Tensor:
        """
        Performs a forward pass through the network.
        This is an abstract method and must be implemented by all subclasses.
        """
        raise NotImplementedError("Subclasses must implement the `forward` method.")

    def get_trainable_weights(self) -> List[tf.Variable]:
        """
        Returns all trainable weights and biases of the model as a flat list.

        This is an abstract method and must be implemented by all subclasses.
        It's used during the initial SGD optimization phase.
        """
        raise NotImplementedError(
            "Subclasses must implement the `get_trainable_weights` method."
        )

    def get_posterior_parameters(self) -> List[tf.Variable]:
        """
        Returns the trainable parameters of the posterior distribution (means and rhos).

        This is an abstract method and must be implemented by all subclasses.
        It's used during the PAC-Bayes optimization phase.
        """
        raise NotImplementedError(
            "Subclasses must implement the `get_posterior_parameters` method."
        )

    def kl_divergence(
        self,
        prior_mean: List[np.ndarray],
        prior_std: float,
        current_posterior_params: List[tf.Variable] = None # Add this argument
    ) -> tf.Tensor:
        """
        Calculates the KL divergence between the posterior and prior distributions.

        Args:
            prior_mean (List[np.ndarray]): Mean of the prior.
            prior_std (float): Standard deviation of the prior.
            current_posterior_params (List[tf.Variable], optional):
                If provided, use these specific posterior params instead of
                self.get_posterior_parameters(). Needed for tf.while_loop.

        Returns:
            tf.Tensor: Scalar KL divergence.
        """
        # Use provided params if available, otherwise get from self
        posterior_params_to_use = current_posterior_params if current_posterior_params is not None else self.get_posterior_parameters()

        # --- Rest of the flattening and calculation logic remains the same ---
        # Just ensure it uses posterior_params_to_use instead of calling self.get_posterior_parameters() again
        posterior_means = posterior_params_to_use[::2]
        posterior_zetas = posterior_params_to_use[1::2]

        # Handle frozen layers (same as before)
        num_posterior_weight_groups = len(posterior_means)
        num_prior_weight_groups = len(prior_mean)
        if num_posterior_weight_groups < num_prior_weight_groups:
            start_index = num_prior_weight_groups - num_posterior_weight_groups
            prior_mean_for_kl = prior_mean[start_index:]
        else:
            prior_mean_for_kl = prior_mean

        # Flattening (same as before)
        flat_post_means = [tf.reshape(t, [-1]) for t in posterior_means]
        flat_post_zetas = [tf.reshape(t, [-1]) for t in posterior_zetas]
        flat_prior_means = [tf.reshape(tf.constant(t, dtype=tf.float32), [-1]) for t in prior_mean_for_kl]

        all_post_means = tf.concat(flat_post_means, axis=0)
        all_post_zetas = tf.concat(flat_post_zetas, axis=0)
        all_prior_means = tf.concat(flat_prior_means, axis=0)

        # Calculation (same as before)
        post_std = tf.exp(all_post_zetas)
        post_var = tf.square(post_std)
        prior_var = tf.square(prior_std)

        kl_vector = 0.5 * (
            2 * tf.math.log(prior_std) - 2 * all_post_zetas +
            (post_var + tf.square(all_post_means - all_prior_means)) / prior_var
            - 1
        )

        return tf.reduce_sum(kl_vector)

    