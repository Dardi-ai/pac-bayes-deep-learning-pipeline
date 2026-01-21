# In pac_bayes_lib/run_experiment.py
import argparse
import json
import numpy as np
from sklearn.decomposition import PCA
from tqdm.auto import tqdm
import csv
import tensorflow as tf
import time 

# tf.keras.mixed_precision.set_global_policy('mixed_float16')
tf.config.experimental.enable_op_determinism()
tf.random.set_seed(1234)

from .data import load_dataset 
from .models import LinearModel, FullyConnectedNetwork, LeNet5, ResNet
from .optimization import run_sgd_training, run_pac_bayes_optimization, evaluate_final_bound, _binary_accuracy

def main(args):
    start_total_time = time.time()
    # --- 1. Load and Prepare Data ---
    (x_train, y_train), (x_test, y_test) = load_dataset(args.dataset)

    # --- DYNAMICALLY DETERMINE INPUT SHAPE ---
    input_dim_flat = x_train.shape[1]
    if args.dataset == 'mnist':
        input_shape_conv = (28, 28, 1)
    else: # cifar10 and svhn
        input_shape_conv = (32, 32, 3)
    
    # Check if the randomize_labels flag is set
    if args.randomize_labels:
        print("\n---!!! TRAINING ON RANDOMIZED LABELS !!!---")
        # Replace true labels with uniformly random binary labels {0, 1}
        y_train = np.random.randint(0, 2, size=y_train.shape).astype('float32')

    print(f"Loaded training data shape: {x_train.shape}")
    print(f"Loaded test data shape: {x_test.shape}")


    # --- 2. Initialize Model ---
    # This section remains largely the same, but we will use the full datasets.
    if args.model_type == 'linear':
        # NOTE: PCA is generally not ideal for multi-channel image data
        if args.pca_components < input_dim_flat:
             pca = PCA(n_components=args.pca_components)
             x_train_processed_np = pca.fit_transform(x_train)
             x_test_processed_np = pca.transform(x_test)
             model_input_dim = args.pca_components
        else:
             x_train_processed_np, x_test_processed_np = x_train, x_test
             model_input_dim = input_dim_flat
        model = LinearModel(input_dim=model_input_dim, output_dim=1)

    elif args.model_type == 'fcn':
        x_train_processed_np, x_test_processed_np = x_train, x_test
        # Use the dynamically determined input dimension
        layer_sizes = [input_dim_flat] + args.fcn_layers + [1]
        model = FullyConnectedNetwork(layer_sizes=layer_sizes)
        
    elif args.model_type == 'lenet':
        # CNNs require the original image structure
        x_train_processed_np = x_train.reshape((-1,) + input_shape_conv)
        x_test_processed_np = x_test.reshape((-1,) + input_shape_conv)
        model = LeNet5(
            channels=tuple(args.lenet_channels),
            kernel_size=args.lenet_kernel_size,
            fc_layers=tuple(args.lenet_fc_layers),
            input_shape=input_shape_conv # Pass the correct input shape
        )

    elif args.model_type == 'resnet':
        x_train_processed_np, x_test_processed_np = x_train, x_test
        model = ResNet(
            input_dim=input_dim_flat, # Use dynamic input dimension
            width=args.resnet_width,
            num_blocks=args.resnet_num_blocks,
            output_dim=1
        )
    
    else:
        raise ValueError("Unknown model type")
    
    num_params = model.get_num_params()

    # Convert all data to TensorFlow Tensors after all CPU-based processing is done.
    print("Creating tf.data.Dataset pipeline...")
    # Create the dataset from the processed numpy arrays
    train_dataset = tf.data.Dataset.from_tensor_slices((x_train_processed_np, y_train))
    num_train_samples = x_train_processed_np.shape[0]

    # Create full tensors, still needed for the evaluation steps
    x_train_tensor = tf.constant(x_train_processed_np, dtype=tf.float32)
    y_train_tensor = tf.constant(y_train, dtype=tf.float32)
    x_test_tensor = tf.constant(x_test_processed_np, dtype=tf.float32)
    y_test_tensor = tf.constant(y_test, dtype=tf.float32)

    # --- 3. Run Pipeline ---
    # This section now uses the full datasets and correct parameters.
    
    # Run SGD Training
    start_sgd_time = time.time()
    final_sgd_weights, random_initial_weights = run_sgd_training(
        model=model,
        train_data=train_dataset,
        num_train_samples=x_train_processed_np.shape[0],
        # Pass SGD params from args
        epochs=args.sgd_epochs,
        batch_size=args.sgd_batch_size,
        learning_rate=args.sgd_learning_rate,
        momentum=args.sgd_momentum
    )
    end_sgd_time = time.time()
    sgd_duration = end_sgd_time - start_sgd_time
    print(f"SGD training completed in {sgd_duration:.2f} seconds.")

    # --- Calculate SGD Train/Test Error ---
    print("Evaluating SGD model...")
    model.set_weights(final_sgd_weights)
    
    # Calculate SGD train error
    sgd_train_logits = model.forward(x_train_tensor, use_posterior=False, training=False)
    sgd_train_acc = _binary_accuracy(y_train_tensor, sgd_train_logits)
    sgd_train_error = 1.0 - sgd_train_acc.numpy()
    
    # Calculate SGD test error
    sgd_test_logits = model.forward(x_test_tensor, use_posterior=False, training=False)
    sgd_test_acc = _binary_accuracy(y_test_tensor, sgd_test_logits)
    sgd_test_error = 1.0 - sgd_test_acc.numpy()

    
    # Run PAC-Bayes Optimization
    start_pac_bayes_time = time.time()
    optimization_results = run_pac_bayes_optimization(
        model=model,
        train_data=train_dataset,
        num_train_samples=num_train_samples,
        prior_mean=random_initial_weights,
        # Pass PAC-Bayes params from args
        lr_initial=args.pac_bayes_lr_initial,
        lr_drop=args.pac_bayes_lr_drop,
        lr_drop_steps=args.pac_bayes_lr_drop_steps,
        epochs=args.pac_bayes_epochs,
        batch_size=num_train_samples, # Full-batch
        delta=args.delta,
        complexity_weight=args.alpha,
        is_random_run=args.randomize_labels
    )
    end_pac_bayes_time = time.time()
    pac_bayes_duration = end_pac_bayes_time - start_pac_bayes_time
    print(f"PAC-Bayes optimization completed in {pac_bayes_duration:.2f} seconds.")

    # Run Final Bound Evaluation
    start_final_bound_time = time.time()
    final_bound_results = evaluate_final_bound(
        model=model,
        train_data=train_dataset,
        num_train_samples=num_train_samples,
        prior_mean=random_initial_weights,
        log_prior_std_final=optimization_results["final_log_prior_std"],
        mc_samples=150000, # UPDATED to match the paper
        delta=args.delta,
        delta_prime=args.delta_prime
    )
    end_final_bound_time = time.time()
    final_bound_duration = end_final_bound_time - start_final_bound_time
    print(f"Final bound evaluation completed in {final_bound_duration:.2f} seconds.")
    
    # --- calculate a stable SNN Test Error ---
    mc_samples_test = 10000  # A sufficient number for a stable estimate
    @tf.function()
    def _calculate_snn_test_error(model, x_test, y_test, num_samples):
        """Calculates average accuracy over multiple posterior samples."""
        i = tf.constant(0, dtype=tf.int32)
        cumulative_accuracy = tf.constant(0.0, dtype=tf.float32)

        def cond(i, cum_acc):
            return i < num_samples

        def body(i, cum_acc):
            logits = model.forward(x_test, use_posterior=True)
            acc = _binary_accuracy(y_test, logits)
            return i + 1, cum_acc + acc

        _, final_cumulative_accuracy = tf.while_loop(
            cond, body, loop_vars=[i, cumulative_accuracy]
        )
        return final_cumulative_accuracy / tf.cast(num_samples, tf.float32)

    print(f"\nCalculating stable SNN Test Error with {mc_samples_test} MC samples (using tf.while_loop)...")
    start_snn_test_time = time.time()
    avg_test_accuracy = _calculate_snn_test_error(model, x_test_tensor, y_test_tensor, mc_samples_test)
    end_snn_test_time = time.time()
    snn_test_duration = end_snn_test_time - start_snn_test_time
    print(f"SNN Test Error calculation completed in {snn_test_duration:.2f} seconds.")
    
    # --- Convert to Python float immediately after calculation ---
    snn_test_error = 1.0 - avg_test_accuracy.numpy()
    end_total_time = time.time()
    total_duration = end_total_time - start_total_time

    # ---  Collect and Save Results ---
    results = {
        "dataset": args.dataset,
        "model_type": args.model_type,
        "pca_components": args.pca_components if args.model_type == 'linear' else None,
        "fcn_layers": args.fcn_layers if args.model_type == 'fcn' else None,
        "lenet_channels": args.lenet_channels if args.model_type == 'lenet' else None,
        "lenet_kernel_size": args.lenet_kernel_size if args.model_type == 'lenet' else None,
        "lenet_fc_layers": args.lenet_fc_layers if args.model_type == 'lenet' else None,
        "resnet_width": args.resnet_width if args.model_type == 'resnet' else None,
        "resnet_num_blocks": args.resnet_num_blocks if args.model_type == 'resnet' else None,
        "alpha": args.alpha,
        "sgd_train_error": sgd_train_error, # Placeholder
        "sgd_test_error": sgd_test_error,
        "snn_train_error": float(final_bound_results["snn_empirical_error"]), # Convert Tensor to float
        "snn_test_error": float(snn_test_error), # Ensure it's a standard float
        "pac_bayes_bound": float(final_bound_results["final_pac_bayes_bound"]), # Ensure it's a standard float
        "kl_divergence": float(final_bound_results["final_kl_divergence"]), # Ensure it's a standard float
        "num_params": int(num_params) if isinstance(num_params, np.number) else num_params, # Ensure integer if it's numpy.int

        # This was added later, after most of the experiments were run; it will be measured for a few sample experiments.
        "sgd_training_time_sec": sgd_duration,
        "pac_bayes_opt_time_sec": pac_bayes_duration,
        "final_bound_eval_time_sec": final_bound_duration,
        "snn_test_error_time_sec": snn_test_duration,
        "total_pipeline_time_sec": total_duration
    }

    # Convert all numpy number types in the results dict to standard Python floats because JSON does not support numpy types.
    results_serializable = {
        key: float(value) if isinstance(value, np.number) else value 
        for key, value in results.items()
    }

    # Save results to JSON file
    with open(args.output_file, 'w') as f:
        json.dump(results_serializable, f, indent=4)
    print(f"Results saved to {args.output_file}")


    # --- FOR CSV OUTPUT ---
    # Create the CSV filename by replacing the extension
    csv_output_file = args.output_file.replace('.json', '.csv')
    
    try:
        with open(csv_output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results_serializable.keys())
            writer.writeheader()
            writer.writerow(results_serializable)
        print(f"Results also saved to {csv_output_file}")
    except IOError as e:
        print(f"Error saving CSV file: {e}")
    

    # ---  PRINT FINAL RESULTS ---
    print("\n--- Final Experiment Results ---")
    max_key_len = max(len(k) for k in results_serializable.keys())
    for key, value in results_serializable.items():
        # Nicely format the key for display
        display_key = key.replace('_', ' ').title()
        
        # Format floats to 4 decimal places, leave other types as they are
        if isinstance(value, float):
            if 'time_sec' in key:
                display_value = f"{value:.3f} s"  # Changed to 3 decimal places
            else:
                display_value = f"{value:.4f}"
        else:
            display_value = value

        print(f"{display_key:<{max_key_len+2}}: {display_value}")

    model_config_str = f"Model: {results_serializable['model_type']}"
    if results_serializable['model_type'] == 'fcn' and results_serializable['fcn_layers']:
        width = results_serializable['fcn_layers'][0]
        depth = len(results_serializable['fcn_layers'])
        model_config_str += f" (Width: {width}, Depth: {depth})"
    elif results_serializable['model_type'] == 'resnet':
        width = results_serializable['resnet_width']
        blocks = results_serializable['resnet_num_blocks']
        model_config_str += f" (Width: {width}, Blocks: {blocks})"
        
    print(f"\nTotal time for {model_config_str} with {results_serializable['num_params']} parameters: {results_serializable['total_pipeline_time_sec']:.3f} seconds. "
          f"(SGD: {results_serializable['sgd_training_time_sec']:.3f}s, "
          f"PAC-Bayes: {results_serializable['pac_bayes_opt_time_sec']:.3f}s, "
          f"MC Bound Eval: {results_serializable['final_bound_eval_time_sec']:.3f}s, "
          f"SNN Test: {results_serializable['snn_test_error_time_sec']:.3f}s)")
    print("--- Experiment Complete! ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run a single PAC-Bayes experiment.")
    # Add all necessary arguments
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10', 'svhn'], help="Dataset to use.")
    parser.add_argument('--model_type', type=str, required=True, choices=['linear', 'fcn', 'lenet', 'resnet'],)
    parser.add_argument('--pca_components', type=int, default=784)
    parser.add_argument('--fcn_layers', type=int, nargs='+', default=[600])
    parser.add_argument('--lenet_channels', type=int, nargs='+', default=[6, 16])
    parser.add_argument('--lenet_kernel_size', type=int, default=5)
    parser.add_argument('--lenet_fc_layers', type=int, nargs='+', default=[120, 84])
    parser.add_argument('--resnet_width', type=int, default=100, help="Width of the hidden layers in the ResNet.")
    parser.add_argument('--resnet_num_blocks', type=int, default=3, help="Number of residual blocks in the ResNet.")
    parser.add_argument('--output_file', type=str, required=True)
    parser.add_argument('--sgd_epochs', type=int, default=20)
    parser.add_argument('--sgd_batch_size', type=int, default=100)
    parser.add_argument('--sgd_learning_rate', type=float, default=0.01)
    parser.add_argument('--sgd_momentum', type=float, default=0.9)
    parser.add_argument('--pac_bayes_epochs', type=int, default=200000)
    parser.add_argument('--pac_bayes_lr_initial', type=float, default=0.001)
    parser.add_argument('--pac_bayes_lr_drop', type=float, default=0.0001)
    parser.add_argument('--pac_bayes_lr_drop_steps', type=int, default=150000)
    parser.add_argument('--delta', type=float, default=0.025)
    parser.add_argument('--delta_prime', type=float, default=0.01)
    parser.add_argument('--randomize_labels', action='store_true', help="If set, train on randomized labels.")
    parser.add_argument('--alpha', type=float, default=1.0, help="Weight for the complexity term in the PAC-Bayes bound.")

    args = parser.parse_args()
    main(args)

    