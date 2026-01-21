import tensorflow as tf
import numpy as np
from typing import List, Tuple
from .network import Network # Use a relative import

class FullyConnectedNetwork(Network):
    """
    A fully connected neural network (FNN/MLP).

    This class builds a multi-layer perceptron with a specified architecture.
    It manages two sets of parameters:
    1. Standard weights and biases for SGD training.
    2. Posterior mean and variance for PAC-Bayes optimization.
    """
    def __init__(self, layer_sizes: List[int], name: str = "FullyConnectedNetwork"):
        """
        Initializes the FNN with the given layer architecture.

        Args:
            layer_sizes (List[int]): A list of integers defining the number of
                                     neurons in each layer, including the input
                                     and output layers (e.g., [784, 600, 1]).
        """
        super().__init__(name=name)
        self.layer_sizes = layer_sizes
        self._layers = []
        self._posterior_params = []

        
        stddev = 0.04  # Standard deviation for weight initialization
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i+1]
            
            # Weights are initialized from a truncated normal distribution for each layer.
            weight_initializer = tf.keras.initializers.TruncatedNormal(
                mean=0.0, stddev=stddev
            )

            # --- Parameters for standard SGD training ---
            w = tf.Variable(
                weight_initializer(shape=(input_dim, output_dim)),
                name=f'layer_{i}_weights'
            )
            # Biases are initialized to 0.1 for the first layer, and 0 otherwise.
            if i == 0:
                bias_initializer = tf.keras.initializers.Constant(0.1)
            else:
                bias_initializer = tf.keras.initializers.Constant(0.0)

            b = tf.Variable(
                bias_initializer(shape=(output_dim,)),
                name=f'layer_{i}_bias'
            )
            self._layers.append({'w': w, 'b': b})

            # --- Parameters for the posterior distribution Q ---
            # Initialize to zeros as they will be set later from the SGD solution after the first phase
            mean_w = tf.Variable(
                tf.zeros(shape=(input_dim, output_dim)),
                name=f'layer_{i}_mean_w'
            )
            zeta_w = tf.Variable(
                tf.zeros(shape=(input_dim, output_dim)),
                name=f'layer_{i}_zeta_w'
            )
            mean_b = tf.Variable(
                tf.zeros(shape=(output_dim,)),
                name=f'layer_{i}_mean_b'
            )
            zeta_b = tf.Variable(
                tf.zeros(shape=(output_dim,)),
                name=f'layer_{i}_zeta_b'
            )
            self._posterior_params.extend([mean_w, zeta_w, mean_b, zeta_b])

    def set_weights(self, new_weights: list):
        """Manually sets the standard SGD weights of the model."""
        sgd_weights = self.get_trainable_weights()
        if len(new_weights) != len(sgd_weights):
            raise ValueError("Incorrect number of weight arrays provided.")
        
        for var, new_val in zip(sgd_weights, new_weights):
            var.assign(new_val)

    def get_num_params(self) -> int:
        """Calculates the total number of trainable parameters in the network."""
        num_params = 0
        for i in range(len(self.layer_sizes) - 1):
            input_dim = self.layer_sizes[i]
            output_dim = self.layer_sizes[i+1]
            num_params += input_dim * output_dim  # Weights
            num_params += output_dim          # Biases
        return num_params

    def initialize_posterior_from_sgd(self, is_random_run: bool, epsilon=1e-20):
        """
        Initializes the posterior parameters based on the trained SGD weights.

        This method should be called after standard SGD training and before
        starting the PAC-Bayes bound optimization. It sets the posterior mean
        to the SGD solution and initializes the posterior variance as per
        the authors' official source code.

        Args:
            epsilon (float): A small value to add for numerical stability
                             to avoid log(0).
        """
        # The authors' source code initializes the log standard deviation (zeta)
        # as log(2 * |w|).
        
        num_layers = len(self._layers)
        for i in range(num_layers):
            # Get the trained SGD weights and biases for the current layer
            w_sgd = self._layers[i]['w']
            b_sgd = self._layers[i]['b']

            # Get the corresponding posterior parameter variables
            mean_w, zeta_w, mean_b, zeta_b = self._posterior_params[i*4:(i+1)*4]

            # 1. Set the posterior mean to the SGD solution
            mean_w.assign(w_sgd)
            mean_b.assign(b_sgd)

            # 2. Initialize zeta according to the authors' source code.
            if is_random_run:
                # For random labels, authors' code uses zeta = log(|w|/10)
                zeta_w_init = tf.math.log(tf.abs(w_sgd) / 10.0 + epsilon)
                zeta_b_init = tf.math.log(tf.abs(b_sgd) / 10.0 + epsilon)
            else:
                # For true labels, authors' code uses zeta = log(|w|)
                zeta_w_init = tf.math.log(tf.abs(w_sgd) + epsilon)
                zeta_b_init = tf.math.log(tf.abs(b_sgd) + epsilon)
            
            zeta_w.assign(zeta_w_init)
            zeta_b.assign(zeta_b_init)

    def forward(self, x: tf.Tensor, use_posterior: bool = False, training: bool = False, current_posterior_params: List[tf.Variable] = None) -> tf.Tensor:
        """
        Performs a forward pass, using either standard weights or the posterior.

        Args:
            x (tf.Tensor): The input tensor.
            use_posterior (bool): If True, samples weights from the posterior.
            training (bool): Flag for layers like BatchNormalization (if used).
            current_posterior_params (List[tf.Variable], optional):
                If provided (and use_posterior is True), use these specific params
                instead of self._posterior_params. Needed for tf.while_loop.
        """
        h = x
        num_layers = len(self.layer_sizes) - 1

        # Decide which parameter list to use
        posterior_params_to_use = current_posterior_params if current_posterior_params is not None else self._posterior_params

        for i in range(num_layers):
            if use_posterior:
                # Sample weights using the explicitly provided or self parameters
                mean_w, zeta_w, mean_b, zeta_b = posterior_params_to_use[i*4:(i+1)*4]
                std_w = tf.exp(zeta_w)
                std_b = tf.exp(zeta_b)

                w = mean_w + std_w * tf.random.normal(mean_w.shape)
                b = mean_b + std_b * tf.random.normal(mean_b.shape)
            else:
                # Use standard weights for SGD
                w = self._layers[i]['w']
                b = self._layers[i]['b']

            h = tf.matmul(h, w) + b
            if i < num_layers - 1:
                h = tf.nn.relu(h)

        return h

    def get_trainable_weights(self) -> List[tf.Variable]:
        """Returns the standard weights and biases for SGD training."""
        weights = []
        for layer in self._layers:
            weights.extend([layer['w'], layer['b']])
        return weights

    def get_posterior_parameters(self) -> List[tf.Variable]:
        """Returns the trainable parameters of the posterior (means and zetas)."""
        return self._posterior_params

class LinearModel(FullyConnectedNetwork):
    """
    A simple linear model for binary classification.
    
    This is a special case of the FullyConnectedNetwork with no hidden layers
    and no activation functions. It inherits all the necessary functionality.
    """
    def __init__(self, input_dim: int, output_dim: int = 1, name: str = "LinearModel"):
        """
        Initializes the Linear Model.

        Args:
            input_dim (int): The number of input features.
            output_dim (int, optional): The number of output features. 
                                        Defaults to 1 for binary classification.
        """
        super().__init__(layer_sizes=[input_dim, output_dim], name=name)


class LeNet5(Network):
    """
    A LeNet-5 style convolutional neural network for MNIST.
    """
    def __init__(self,
                 channels: Tuple[int, int] = (6, 16),
                 kernel_size: int = 5,
                 fc_layers: Tuple[int, int] = (120, 84),
                 input_shape: Tuple[int, int, int] = (28, 28, 1),
                 name: str = "LeNet5"):
        super().__init__(name=name)
        self.channels = channels
        self.kernel_size = kernel_size
        self.fc_layers = fc_layers
        self.input_shape = input_shape
        
        self._layers = []
        self._posterior_params = []
        
        # --- Layer Definitions ---
        # Conv Layer 1
        self._add_conv_layer(input_channels=self.input_shape[2], output_channels=channels[0], layer_idx=0)
        
        # Conv Layer 2
        self._add_conv_layer(input_channels=channels[0], output_channels=channels[1], layer_idx=1)

         # Calculate the dimension of the feature map after two Conv->Pool blocks
        def conv_pool_out_dim(in_dim, k_size):
            # After 'VALID' convolution
            conv_out = in_dim - k_size + 1
            # After 2x2 max pooling
            pool_out = conv_out // 2
            return pool_out
        
        # Calculate final dimension after two blocks starting with 28x28
        h_out_1 = conv_pool_out_dim(self.input_shape[0], self.kernel_size) # Use dynamic height
        w_out_1 = conv_pool_out_dim(self.input_shape[1], self.kernel_size) # Use dynamic width
        h_out_2 = conv_pool_out_dim(h_out_1, self.kernel_size)
        w_out_2 = conv_pool_out_dim(w_out_1, self.kernel_size)
        self.flattened_dim = h_out_2 * w_out_2 * self.channels[1]
        
        # FC Layer 1
        self._add_fc_layer(input_dim=self.flattened_dim, output_dim=fc_layers[0], layer_idx=2)
        
        # FC Layer 2
        self._add_fc_layer(input_dim=fc_layers[0], output_dim=fc_layers[1], layer_idx=3)
        
        # Output Layer
        self._add_fc_layer(input_dim=fc_layers[1], output_dim=1, layer_idx=4)


    def _add_conv_layer(self, input_channels: int, output_channels: int, layer_idx: int):
        k = self.kernel_size
        w_shape = (k, k, input_channels, output_channels)
        b_shape = (output_channels,)
        
        w_init = tf.keras.initializers.TruncatedNormal(stddev=0.04)
        if layer_idx == 0:
            b_init = tf.keras.initializers.Constant(0.1)
        else:
            b_init = tf.keras.initializers.Constant(0.0)

        # SGD params
        w = tf.Variable(w_init(shape=w_shape), name=f'conv_{layer_idx}_w')
        b = tf.Variable(b_init(shape=b_shape), name=f'conv_{layer_idx}_b')
        self._layers.append({'w': w, 'b': b})

        # Posterior params
        mean_w = tf.Variable(tf.zeros(w_shape), name=f'conv_{layer_idx}_mean_w')
        zeta_w = tf.Variable(tf.zeros(w_shape), name=f'conv_{layer_idx}_zeta_w')
        mean_b = tf.Variable(tf.zeros(b_shape), name=f'conv_{layer_idx}_mean_b')
        zeta_b = tf.Variable(tf.zeros(b_shape), name=f'conv_{layer_idx}_zeta_b')
        self._posterior_params.extend([mean_w, zeta_w, mean_b, zeta_b])

    def _add_fc_layer(self, input_dim: int, output_dim: int, layer_idx: int):
        w_shape = (input_dim, output_dim)
        b_shape = (output_dim,)

        w_init = tf.keras.initializers.TruncatedNormal(stddev=0.04)
        if layer_idx == 0:
            b_init = tf.keras.initializers.Constant(0.1)
        else:
            b_init = tf.keras.initializers.Constant(0.0)

        # SGD params
        w = tf.Variable(w_init(shape=w_shape), name=f'fc_{layer_idx}_w')
        b = tf.Variable(b_init(shape=b_shape), name=f'fc_{layer_idx}_b')
        self._layers.append({'w': w, 'b': b})

        # Posterior params
        mean_w = tf.Variable(tf.zeros(w_shape), name=f'fc_{layer_idx}_mean_w')
        zeta_w = tf.Variable(tf.zeros(w_shape), name=f'fc_{layer_idx}_zeta_w')
        mean_b = tf.Variable(tf.zeros(b_shape), name=f'fc_{layer_idx}_mean_b')
        zeta_b = tf.Variable(tf.zeros(b_shape), name=f'fc_{layer_idx}_zeta_b')
        self._posterior_params.extend([mean_w, zeta_w, mean_b, zeta_b])

    def get_num_params(self) -> int:
        return sum(np.prod(v.shape) for v in self.get_trainable_weights()) # v iterates through the list of trainable weights and np.prod(v.shape) calculates the number of elements in each weight tensor

    def set_weights(self, new_weights: list):
        sgd_weights = self.get_trainable_weights()
        if len(new_weights) != len(sgd_weights):
            raise ValueError("Incorrect number of weight arrays provided.")
        for var, new_val in zip(sgd_weights, new_weights):
            var.assign(new_val) # overwrite the value of var with new_val
            
    def initialize_posterior_from_sgd(self, is_random_run: bool =False, epsilon=1e-20):
        num_layers = len(self._layers)
        for i in range(num_layers):
            w_sgd = self._layers[i]['w']
            b_sgd = self._layers[i]['b']
            mean_w, zeta_w, mean_b, zeta_b = self._posterior_params[i*4:(i+1)*4]

            # 1. Set the posterior mean to the SGD solution
            mean_w.assign(w_sgd)
            mean_b.assign(b_sgd)

            # 2. Initialize zeta.
            # NOTE: For the most faithful replication, we follow the authors' source code,
            # which initializes zeta = log(|w|) rather than the zeta = 0.5*log(|w|)
            # that would be derived from the paper's text (s=|w|).
            if is_random_run:
                # For random labels, authors' code uses zeta = log(|w|/10)
                zeta_w_init = tf.math.log(tf.abs(w_sgd) / 10.0 + epsilon)
                zeta_b_init = tf.math.log(tf.abs(b_sgd) / 10.0 + epsilon)
            else:
                # For true labels, authors' code uses zeta = log(|w|)
                zeta_w_init = tf.math.log(tf.abs(w_sgd) + epsilon)
                zeta_b_init = tf.math.log(tf.abs(b_sgd) + epsilon)
        
            zeta_w.assign(zeta_w_init)
            zeta_b.assign(zeta_b_init)

    def forward(self, x: tf.Tensor, use_posterior: bool = False, training: bool = False) -> tf.Tensor:
        # Input shape for Conv2D must be (batch, height, width, channels)
        h = tf.reshape(x, [-1, self.input_shape[0], self.input_shape[1], self.input_shape[2]]) # Use dynamic shape

        # Layer 1: Conv -> ReLU -> Pool
        h = self._apply_conv_block(h, layer_idx=0, use_posterior=use_posterior)
        
        # Layer 2: Conv -> ReLU -> Pool
        h = self._apply_conv_block(h, layer_idx=1, use_posterior=use_posterior)
        
        # Flatten
        h = tf.reshape(h, [-1, self.flattened_dim])
        
        # Layer 3: FC -> ReLU
        h = self._apply_fc_block(h, layer_idx=2, use_posterior=use_posterior, activation=tf.nn.relu)
        
        # Layer 4: FC -> ReLU
        h = self._apply_fc_block(h, layer_idx=3, use_posterior=use_posterior, activation=tf.nn.relu)
        
        # Layer 5: Output
        h = self._apply_fc_block(h, layer_idx=4, use_posterior=use_posterior, activation=None)
        
        return h

    def _apply_conv_block(self, h, layer_idx, use_posterior):
        if use_posterior:
            mean_w, zeta_w, mean_b, zeta_b = self._posterior_params[layer_idx*4 : (layer_idx+1)*4]
            std_w, std_b = tf.exp(zeta_w), tf.exp(zeta_b)
            # Cast sampled weights/biases to match h's dtype
            w = tf.cast(mean_w + std_w * tf.random.normal(mean_w.shape), h.dtype)
            b = tf.cast(mean_b + std_b * tf.random.normal(mean_b.shape), h.dtype)
        else:
            w, b = self._layers[layer_idx]['w'], self._layers[layer_idx]['b']
            # Cast SGD weights/biases to match h's dtype
            w = tf.cast(w, h.dtype)
            b = tf.cast(b, h.dtype)
            
        h = tf.nn.conv2d(h, w, strides=[1, 1, 1, 1], padding='VALID') + b
        h = tf.nn.relu(h)
        h = tf.nn.max_pool(h, ksize=[1, 2, 2, 1], strides=[1, 2, 2, 1], padding='VALID')
        return h
    
    def _apply_fc_block(self, h, layer_idx, use_posterior, activation):
        layer_offset = 2 # Because there are 2 conv layers before the fc layers
        if use_posterior:
            # Note: posterior_params indexing here should be adjusted based on
            # how you flattened them after conv layers. This might need careful review
            # if your _posterior_params is a single flat list. Assuming layer_idx directly maps.
            mean_w, zeta_w, mean_b, zeta_b = self._posterior_params[(layer_idx)*4 : (layer_idx+1)*4]
            std_w, std_b = tf.exp(zeta_w), tf.exp(zeta_b)
            # Cast sampled weights/biases to match h's dtype
            w = tf.cast(mean_w + std_w * tf.random.normal(mean_w.shape), h.dtype)
            b = tf.cast(mean_b + std_b * tf.random.normal(mean_b.shape), h.dtype)
        else:
             w, b = self._layers[layer_idx]['w'], self._layers[layer_idx]['b']
             # Cast SGD weights/biases to match h's dtype
             w = tf.cast(w, h.dtype)
             b = tf.cast(b, h.dtype)

        h = tf.matmul(h, w) + b
        if activation:
            h = activation(h)
        return h

    def get_trainable_weights(self) -> List[tf.Variable]:
        weights = []
        for layer in self._layers:
            weights.extend([layer['w'], layer['b']])
        return weights

    def get_posterior_parameters(self) -> List[tf.Variable]:
        """
        Returns the trainable parameters of the posterior for ONLY the
        fully-connected layers.
        """
        # The first 8 parameters in the list correspond to the 2 conv layers
        # (mean_w, zeta_w, mean_b, zeta_b for each).
        # We return everything AFTER the first 8.
        return self._posterior_params[8:]
    

class ResNet(Network):
    """
    A Fully-Connected Residual Network with Batch Normalization.
    """
    def __init__(self, input_dim: int, width: int, num_blocks: int, output_dim: int = 1, name: str = "ResNet"):
        super().__init__(name=name)
        self.input_dim = input_dim
        self.width = width
        self.num_blocks = num_blocks
        self.output_dim = output_dim
        
        self._layers = []
        self._posterior_params = []
        
        # --- Build Network ---
        # 1. Input Layer
        self._add_fc_layer(input_dim, width, "input_layer", with_bn=False) # No BN on first layer
        
        # 2. Residual Blocks
        for i in range(num_blocks):
            self._add_residual_block(i, width)
            
        # 3. Output Layer
        self._add_fc_layer(width, output_dim, "output_layer", with_bn=False, is_output=True)

    def _add_fc_layer(self, input_dim, output_dim, name, with_bn=True, is_output=False):
        # --- SGD Parameters ---
        weight_initializer = tf.keras.initializers.TruncatedNormal(stddev=0.04)
        w = tf.Variable(weight_initializer(shape=(input_dim, output_dim)), name=f'{name}_w')
        if name == "input_layer":
            bias_initializer = tf.keras.initializers.Constant(0.1)
        else:
            bias_initializer = tf.keras.initializers.Constant(0.0)
        b = tf.Variable(bias_initializer(shape=(output_dim,)), name=f'{name}_b')
        layer_params = {'w': w, 'b': b, 'type': 'fc', 'with_bn': with_bn and not is_output}
        
        if with_bn and not is_output:
            bn = tf.keras.layers.BatchNormalization(name=f'{name}_bn')
            # Build the BN layer to initialize gamma and beta
            bn.build(input_shape=(None, output_dim))
            layer_params['bn_layer'] = bn
        self._layers.append(layer_params)
        
        # --- Posterior Parameters ---
        mean_w = tf.Variable(tf.zeros_like(w), name=f'{name}_mean_w')
        zeta_w = tf.Variable(tf.zeros_like(w), name=f'{name}_zeta_w')
        mean_b = tf.Variable(tf.zeros_like(b), name=f'{name}_mean_b')
        zeta_b = tf.Variable(tf.zeros_like(b), name=f'{name}_zeta_b')
        self._posterior_params.extend([mean_w, zeta_w, mean_b, zeta_b])
        
        if with_bn and not is_output:
            mean_gamma = tf.Variable(tf.zeros_like(bn.gamma), name=f'{name}_mean_gamma') # gamma for scaling
            zeta_gamma = tf.Variable(tf.zeros_like(bn.gamma), name=f'{name}_zeta_gamma')
            mean_beta = tf.Variable(tf.zeros_like(bn.beta), name=f'{name}_mean_beta') # beta for shifting
            zeta_beta = tf.Variable(tf.zeros_like(bn.beta), name=f'{name}_zeta_beta')
            self._posterior_params.extend([mean_gamma, zeta_gamma, mean_beta, zeta_beta])

    def _add_residual_block(self, block_idx, width):
        # Each block has two FC layers with BN
        block_name = f"res_block_{block_idx}"
        self._add_fc_layer(width, width, f"{block_name}_fc1")
        self._add_fc_layer(width, width, f"{block_name}_fc2")

    def forward(self, x: tf.Tensor, use_posterior: bool = False, training: bool = False) -> tf.Tensor:
        if use_posterior:
            return self._forward_posterior(x)
        else:
            return self._forward_sgd(x, training=training)

    def _forward_sgd(self, x: tf.Tensor, training: bool) -> tf.Tensor:
        h = x
        for layer_info in self._layers:
            w, b = layer_info['w'], layer_info['b']
            is_second_in_block = 'fc2' in w.name
            if 'fc1' in w.name:
                h_in = h
            h = tf.matmul(h, tf.cast(w, h.dtype)) + tf.cast(b, h.dtype)
            if layer_info['with_bn']:
                h = layer_info['bn_layer'](h, training=training)
            if is_second_in_block:
                h += tf.cast(h_in, h.dtype)
                h = tf.nn.relu(h)
            elif 'input_layer' in w.name or 'fc1' in w.name:
                h = tf.nn.relu(h)
        return h

    def _forward_posterior(self, x: tf.Tensor) -> tf.Tensor:
        h = x
        pp_idx = 0 # Posterior parameter index
        for layer_info in self._layers:
            activation = tf.nn.relu if 'res_block' in layer_info['w'].name or 'input_layer' in layer_info['w'].name else None
            is_second_in_block = 'fc2' in layer_info['w'].name

            # Store input for residual connection
            if 'fc1' in layer_info['w'].name:
                h_in = h
            
            # Sample w, b
            mean_w, zeta_w, mean_b, zeta_b = self._posterior_params[pp_idx:pp_idx+4]
            pp_idx += 4
            w_sampled = tf.cast(mean_w + tf.exp(zeta_w) * tf.random.normal(mean_w.shape), h.dtype)
            b_sampled = tf.cast(mean_b + tf.exp(zeta_b) * tf.random.normal(mean_b.shape), h.dtype)

            # Apply dense layer
            h = tf.matmul(h, w_sampled) + b_sampled

            if layer_info['with_bn']:
                # Sample gamma, beta
                mean_gamma, zeta_gamma, mean_beta, zeta_beta = self._posterior_params[pp_idx:pp_idx+4]
                pp_idx += 4
                gamma_sampled = tf.cast(mean_gamma + tf.exp(zeta_gamma) * tf.random.normal(mean_gamma.shape), h.dtype)
                beta_sampled = tf.cast(mean_beta + tf.exp(zeta_beta) * tf.random.normal(mean_beta.shape), h.dtype)

                batch_mean, batch_var = tf.nn.moments(h, axes=[0])
                h = tf.nn.batch_normalization(h, batch_mean, batch_var, beta_sampled, gamma_sampled, 1e-5)
            
            # Apply activation and residual connection
            if is_second_in_block:
                h = h + tf.cast(h_in, h.dtype) # Residual connection
                h = tf.nn.relu(h) # Activation after add
            elif activation:
                h = activation(h)
        return h

    def get_num_params(self) -> int:
        return sum(np.prod(v.shape) for v in self.get_trainable_weights())

    def get_trainable_weights(self) -> List[tf.Variable]:
        weights = []
        for layer in self._layers:
            weights.extend([layer['w'], layer['b']])
            if layer.get('with_bn', False):
                weights.extend(layer['bn_layer'].trainable_weights) # gamma and beta
        return weights

    def get_posterior_parameters(self) -> List[tf.Variable]:
        return self._posterior_params

    def initialize_posterior_from_sgd(self, is_random_run: bool = False, epsilon=1e-20):
        sgd_weights = self.get_trainable_weights()
        # The posterior_params list is flattened in the order:
        # mean_w, zeta_w, mean_b, zeta_b, mean_gamma, zeta_gamma, mean_beta, zeta_beta, etc.
        for i in range(len(sgd_weights)):
            sgd_param = sgd_weights[i]
            mean_param = self._posterior_params[i * 2]
            zeta_param = self._posterior_params[i * 2 + 1]
            
            # 1. Set the posterior mean to the corresponding SGD parameter
            mean_param.assign(sgd_param)

            # 2. Initialize zeta based on whether the labels were random,
            #    following the authors' source code for faithful replication.
            if is_random_run:
                # For random labels, authors' code uses zeta = log(|param|/10)
                zeta_init = tf.math.log(tf.abs(sgd_param) / 10.0 + epsilon)
            else:
                # For true labels, authors' code uses zeta = log(|param|)
                zeta_init = tf.math.log(tf.abs(sgd_param) + epsilon)
            
            zeta_param.assign(zeta_init)

    def set_weights(self, new_weights: list):
        sgd_weights = self.get_trainable_weights()
        if len(new_weights) != len(sgd_weights):
            raise ValueError("Incorrect number of weight arrays provided.")
        for var, new_val in zip(sgd_weights, new_weights):
            var.assign(new_val)