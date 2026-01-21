import tensorflow as tf
import numpy as np
from tqdm.notebook import tqdm
from typing import List, Tuple, Dict, Any

from .models import Network

# --- Helper Functions ---

def _binary_classification_loss(y_true, y_pred_logits):
    """
    Computes the binary logistic loss in a numerically stable way, matching the
    formula from the paper: log(1 + exp(-y*f(x)))/log(2), where y is in {-1, 1}.

    Args:
        y_true (tf.Tensor): True labels, assumed to be in {0, 1}.
        y_pred_logits (tf.Tensor): The raw output (logits) from the model.

    Returns:
        tf.Tensor: A scalar tensor representing the mean loss.
    """
    target_dtype = y_pred_logits.dtype

    # ---  Cast y_true to the target_dtype immediately ---
    y_true_cast = tf.cast(y_true, target_dtype)

    # Cast constants to match the target_dtype
    two_point_zero_cast = tf.constant(2.0, dtype=target_dtype)
    one_point_zero_cast = tf.constant(1.0, dtype=target_dtype)

    # Convert labels from {0, 1} to {-1, 1} for the loss calculation
    # Use the casted y_true_cast for this operation
    y_true_pm_one = two_point_zero_cast * y_true_cast - one_point_zero_cast
    
    # The exponent in the formula is -y*f(x)
    # y_true_pm_one is already float16, so no further cast needed here
    exponent = -y_true_pm_one * y_pred_logits

    # tf.nn.softplus(x) computes log(exp(x) + 1) in a numerically stable way.
    unscaled_loss = tf.nn.softplus(exponent)
    
    # Apply the scaling factor from the paper
    # Ensure the divisor has the same dtype as unscaled_loss
    scaled_loss = unscaled_loss / tf.math.log(tf.constant(2.0, dtype=unscaled_loss.dtype))
    
    return tf.reduce_mean(scaled_loss)

def _binary_accuracy(y_true, y_pred_logits):
    """Computes the binary classification accuracy."""
    y_true_cast = tf.cast(y_true, y_pred_logits.dtype)
    preds = tf.round(tf.nn.sigmoid(y_pred_logits)) 
    return tf.reduce_mean(tf.cast(tf.equal(y_true_cast, preds), tf.float32))

def _kl_inverse(q: float, c: float, num_newton_steps: int = 10) -> float:
    """
    Computes the inverse of the KL divergence for Bernoulli distributions.
    This is a direct implementation of the logic in Appendix A of the paper.
    Finds p such that KL(q || p) = c.
    """
    if c < 0:
        raise ValueError("Complexity term c cannot be negative.")
    if q < 0 or q > 1:
        raise ValueError("Empirical error q must be between 0 and 1.")
    
    # When q=0, KL(q||p) simplifies to -log(1-p).
    # So if c = -log(1-p), then p = 1 - exp(-c).
    # We check if q is very close to zero for numerical stability.
    if q < 1e-10:
        return 1.0 - np.exp(-c)

    # Initial guess using a simpler bound, as described in the paper's appendix
    p = q + np.sqrt(c / 2.0)
    # if p >= 1.0:
    #     return 1.0
    
    # Newton's method for root finding
    for _ in range(num_newton_steps):
        # if p >= 1.0: return 1.0
        if p <= 0.0: return 0.0

        p_clipped = np.clip(p, 1e-10, 1.0 - 1e-10)

        kl_val = q * np.log(q / p_clipped) + (1 - q) * np.log((1 - q) / (1 - p_clipped))
        h = kl_val - c
        h_prime = (1 - q) / (1 - p_clipped) - q / p_clipped

        # Avoid division by zero
        p = p - h / (h_prime + 1e-8)
        
    # return p if p <= 1.0 else 1.0
    return p

# --- Custom Learning Rate Schedule ---
class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
  """
  Custom learning rate schedule that drops the LR after a fixed number of steps.
  This matches the schedule described in the Dziugaite & Roy paper.
  """
  def __init__(self, initial_learning_rate, drop_learning_rate, drop_steps):
    super(CustomSchedule, self).__init__()
    self.initial_learning_rate = initial_learning_rate
    self.drop_learning_rate = drop_learning_rate
    self.drop_steps = drop_steps

  def __call__(self, step):
    return tf.cond(
        step < self.drop_steps,
        lambda: self.initial_learning_rate,
        lambda: self.drop_learning_rate
    )


# --- Main Optimization Functions ---

def run_sgd_training(
    model: Network,
    train_data: tf.data.Dataset,
    num_train_samples: int,
    epochs: int,
    batch_size: int,
    learning_rate: float = 0.01,
    momentum: float = 0.9
) -> Tuple[List[tf.Variable], List[tf.Variable]]:
    """
    Performs standard SGD training.
    """ 
    train_dataset = train_data.shuffle(buffer_size=num_train_samples).batch(batch_size)

    optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=momentum)
    # optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
    trainable_weights = model.get_trainable_weights()

    initial_weights = [tf.identity(var) for var in trainable_weights]

    full_train_dataset = train_data.batch(num_train_samples) # single batch with all data
    x_train_full, y_train_full = next(iter(full_train_dataset)) # standard way to get a single batch from tf.data.Dataset object and load it as tensors (syntax close to tuple unpacking)

    # tf.function to compile the training step for performance on the local NVidia GPU 
    @tf.function()
    def _train_step(x_batch, y_batch):
        # Apply gradients for one step
        # tf.GradientTape records operations for automatic differentiation
        with tf.GradientTape() as tape:
            logits = model.forward(x_batch, use_posterior=False, training=True)
            loss = _binary_classification_loss(y_batch, logits)
            # scaled_loss = optimizer.get_scaled_loss(loss)
        grads = tape.gradient(loss, trainable_weights)

        # grads = optimizer.get_unscaled_gradients(scaled_grads)

        # Could use gradient clipping in the experiments, but the authors do not, so I didn't either
        # clip_norm = 5.0 
        # if clip_norm > 0: 
            # grads, _ = tf.clip_by_global_norm(grads, clip_norm)

        optimizer.apply_gradients(zip(grads, trainable_weights)) # Apply the gradients to update the weights
        return loss # We return the loss for logging purposes, in order to print it every epoch or so if needed

    @tf.function()
    def _eval_step(x_full, y_full):
        logits_eval = model.forward(x_full, use_posterior=False, training=False)
        return _binary_accuracy(y_full, logits_eval)

    print("Starting SGD training...")
    for epoch in range(epochs):
        for step, (x_batch, y_batch) in enumerate(train_dataset):
            # Call the compiled training step
            loss = _train_step(x_batch, y_batch)
        
        # Call the compiled evaluation step
        acc = _eval_step(x_train_full, y_train_full)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - Accuracy: {acc:.4f}")

    print("SGD training complete.")
    return trainable_weights, initial_weights



def run_pac_bayes_optimization(
    model: Network,
    train_data: tf.data.Dataset,
    num_train_samples: int,
    prior_mean: List[tf.Tensor],
    lr_initial: float,
    lr_drop: float,
    lr_drop_steps: int,
    epochs: int,
    batch_size: int,
    delta: float = 0.025,
    complexity_weight: float = 1.0,
    is_random_run: bool = False,
    record_interval: int = 100
) -> Dict[str, Any]:
    """
    Optimizes the PAC-Bayes bound using the exact formula from the paper.
    """
    train_dataset = train_data.batch(batch_size).prefetch(tf.data.AUTOTUNE) 
    # Get a single batch of the full dataset
    x_full, y_full = next(iter(train_dataset))

    lr_schedule = CustomSchedule(
        initial_learning_rate=lr_initial,
        drop_learning_rate=lr_drop,
        drop_steps=lr_drop_steps
    )  
    
    # Initialize log_prior_std to -3.0, which corresponds to an initial
    # prior variance lambda of e^-6, as mentioned in Section 4.3.
    log_prior_std = tf.Variable(-3.0, name='log_prior_std', dtype=tf.float32)

    # Pass the flag to the model's initialization method
    model.initialize_posterior_from_sgd(is_random_run=is_random_run)

    posterior_params = model.get_posterior_parameters()
    # The optimizer now trains the posterior params AND the prior's std dev
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=lr_schedule, rho=0.9, epsilon=1e-6)
    # optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
    trainable_vars = posterior_params + [log_prior_std]

    num_record_steps = tf.cast(tf.math.ceil(epochs / record_interval), dtype=tf.int32)
    @tf.function() # This function is now compiled for performance
    def _pac_bayes_training_loop_with_recording(x_batch, y_batch, initial_epoch, total_epochs, initial_vars, record_interval_tensor, num_record_steps_tensor):

        """A compiled function containing the tf.while_loop."""

        # Initialize TensorArrays to store history
        bound_history_ta = tf.TensorArray(tf.float32, size=num_record_steps_tensor, dynamic_size=False, clear_after_read=False)
        risk_history_ta = tf.TensorArray(tf.float32, size=num_record_steps_tensor, dynamic_size=False, clear_after_read=False)
        complexity_history_ta = tf.TensorArray(tf.float32, size=num_record_steps_tensor, dynamic_size=False, clear_after_read=False)
        iteration_indices_ta = tf.TensorArray(tf.int32, size=num_record_steps_tensor, dynamic_size=False, clear_after_read=False)
        
        # Define the condition for the while loop
        def cond(epoch, *_):
            return epoch < total_epochs

        # Define the body of the while loop
        def body(epoch, ta_idx, bh_ta, rh_ta, ch_ta, ii_ta, *loop_vars):
            # loop_vars contains the current TENSOR values of the trainable variables
            current_trainable_vars_list = list(loop_vars)
            current_posterior_params = current_trainable_vars_list[:-1] # All but the last one
            current_log_prior_std = current_trainable_vars_list[-1]    # The last one

            with tf.GradientTape() as tape:
                # Explicitly watch the current tensors
                tape.watch(current_trainable_vars_list)

                # --- Pass current params explicitly ---
                logits = model.forward(x_batch, use_posterior=True, current_posterior_params=current_posterior_params)
                empirical_risk = _binary_classification_loss(y_batch, logits)

                prior_std = tf.exp(current_log_prior_std)
                # --- Pass current params explicitly ---
                kl = model.kl_divergence(prior_mean, prior_std, current_posterior_params=current_posterior_params)

                # --- Bound Calculation Logic (same as before) ---
                b, c = 100.0, 0.1
                lambda_val = tf.square(prior_std)
                inner_log = tf.math.log(c / (lambda_val + 1e-30)) # same in Maurer 2004, and Langford and Seeger 2001
                safe_argument = tf.maximum(b * inner_log, 1e-30) # it's the same
                union_bound_term = 2 * tf.math.log(safe_argument) # the same
                #log_term = tf.math.log((np.pi**2 * tf.sqrt(tf.cast(num_train_samples, dtype=tf.float32))) / (3 * delta)) # Maurer 2004
                log_term = tf.math.log((np.pi**2 * tf.cast(num_train_samples, dtype=tf.float32)) / (6 * delta)) # Langford and Seeger 2001
                # B_RE = (kl + union_bound_term + log_term) / float(num_train_samples) #Maurer 2004
                B_RE = (kl + union_bound_term + log_term) / float(num_train_samples - 1) # Langford and Seeger 2001
                complexity_component = tf.sqrt(tf.maximum(B_RE, 0.0) / 2.0)
                weighted_complexity_term = complexity_weight * complexity_component
                pac_bayes_objective = empirical_risk + weighted_complexity_term
                # scaled_objective = optimizer.get_scaled_loss(pac_bayes_objective)
            
            grads = tape.gradient(pac_bayes_objective, current_trainable_vars_list)
            
            # --- Gradient checking and application (same as before, using original tf.Variables) ---
            # IMPORTANT: Apply gradients to the *original* tf.Variables, NOT loop_vars
            original_trainable_vars = trainable_vars # trainable_vars from the outer scope
            # ... (Check for None grads) ...
            safe_grads_and_vars = [(g, v) for g, v in zip(grads, original_trainable_vars) if g is not None]
            if safe_grads_and_vars: # Only apply if grads exist
                clipped_grads = [g for g, v in safe_grads_and_vars] # Extract grads only
                clipped_grads, _ = tf.clip_by_global_norm(clipped_grads, 5.0)
                vars_to_update = [v for g, v in safe_grads_and_vars] # Extract corresponding vars
                optimizer.apply_gradients(zip(clipped_grads, vars_to_update))
            else:
                 tf.print("FATAL ERROR: No gradients computed for any variable at epoch", epoch + 1)
                 # Handle error - maybe return special values or raise exception if possible in tf.function

            # Clipping logic for variables
            # log_prior_std.assign(tf.clip_by_value(log_prior_std, -20.0, -1.1513))
            # for param in posterior_params:
            #     param.assign(tf.clip_by_value(param, -100.0, 100.0))

            def record_values():
                new_bh_ta = bh_ta.write(ta_idx, pac_bayes_objective) # Value from tape context
                new_rh_ta = rh_ta.write(ta_idx, empirical_risk)      # Value from tape context
                new_ch_ta = ch_ta.write(ta_idx, weighted_complexity_term) # Value from tape context
                new_ii_ta = ii_ta.write(ta_idx, epoch + 1)
                return ta_idx + 1, new_bh_ta, new_rh_ta, new_ch_ta, new_ii_ta

            def skip_record():
                return ta_idx, bh_ta, rh_ta, ch_ta, ii_ta

            # Record metrics every 'record_interval' steps
            new_ta_idx, new_bh_ta, new_rh_ta, new_ch_ta, new_ii_ta = tf.cond(
                tf.equal((epoch + 1) % record_interval_tensor, 0),
                record_values,
                skip_record
            )

            print_interval_display = tf.constant(10000, dtype=tf.int32) # Print less often than recording
            if tf.equal((epoch + 1) % print_interval_display, 0):
                 tf.print("Epoch", epoch + 1, "/", total_epochs, "-> Bound:", pac_bayes_objective, "Risk:", empirical_risk, "Weighted Cmplx:", weighted_complexity_term, "KL:", kl)

            updated_trainable_tensors = [tf.identity(v) for v in original_trainable_vars]

            return [epoch + 1, new_ta_idx, new_bh_ta, new_rh_ta, new_ch_ta, new_ii_ta] + updated_trainable_tensors
        
        # --- 3. Run the Loop ---
        initial_ta_idx = tf.constant(0, dtype=tf.int32)
        final_loop_vars = tf.while_loop(
            cond,
            body,
            loop_vars=[initial_epoch, initial_ta_idx, bound_history_ta, risk_history_ta, complexity_history_ta, iteration_indices_ta] + initial_vars,
            parallel_iterations=1
        )


        # Extract final values and histories
        final_epoch, final_ta_idx, final_bh_ta, final_rh_ta, final_ch_ta, final_ii_ta, *final_trainable_vars = final_loop_vars

        # Stack TensorArrays into Tensors
        bound_history = final_bh_ta.stack()
        risk_history = final_rh_ta.stack()
        complexity_history = final_ch_ta.stack()
        iteration_indices = final_ii_ta.stack()

        final_logits = model.forward(x_batch, use_posterior=True)
        final_risk = _binary_classification_loss(y_batch, final_logits)
        final_prior_std = tf.exp(log_prior_std)
        final_kl = model.kl_divergence(prior_mean, final_prior_std)

        b, c = 100.0, 0.1
        lambda_val = tf.square(final_prior_std)
        inner_log = tf.math.log(c / (lambda_val + 1e-30))
        safe_argument = tf.maximum(b * inner_log, 1e-30)
        union_bound_term = 2 * tf.math.log(safe_argument)
        log_term = tf.math.log((np.pi**2 * tf.sqrt(tf.cast(num_train_samples, dtype=tf.float32))) / (3 * delta))
        final_bre = (final_kl + union_bound_term + log_term) / float(num_train_samples)
        final_complexity_component = tf.sqrt(tf.maximum(final_bre, 0.0) / 2.0)
        final_weighted_complexity_term = complexity_weight * final_complexity_component
        final_bound = final_risk + final_weighted_complexity_term

        return final_bound, final_risk, final_kl, bound_history, risk_history, complexity_history, iteration_indices
        
    # --- Execute the Compiled Function ---
    print("Starting PAC-Bayes optimization with recording...")
    record_interval_tf = tf.constant(record_interval, dtype=tf.int32)

    # Convert initial variables to tensors ONLY for the initial loop_vars
    initial_var_tensors = [tf.identity(v) for v in trainable_vars]

    final_bound, final_risk, final_kl, bound_hist, risk_hist, complexity_hist, iter_indices = \
        _pac_bayes_training_loop_with_recording(
            x_full, y_full,
            initial_epoch=tf.constant(0, dtype=tf.int32),
            total_epochs=tf.constant(epochs, dtype=tf.int32),
            # Pass the initial TENSOR values
            initial_vars=initial_var_tensors,
            record_interval_tensor=record_interval_tf,
            num_record_steps_tensor=num_record_steps
    )
    print("PAC-Bayes optimization complete.")

    return {
        "final_bound": final_bound.numpy(),
        "final_risk": final_risk.numpy(),
        "final_kl": final_kl.numpy(),
        "final_log_prior_std": log_prior_std.numpy(),
        "bound_history": bound_hist.numpy(),
        "risk_history": risk_hist.numpy(),
        "complexity_history": complexity_hist.numpy(),
        "iteration_indices": iter_indices.numpy() # Iterations where data was recorded
    }

    

# This is the final bound after we optimize the posterior parameters and the prior's std dev.
# It uses the logic from Section 3.3 of the paper, which is a rigorous PAC-Bayes bound.
# It uses Monte Carlo estimation to evaluate the bound. 
# and a nested KL-inversion to compute the final bound.
# This is the final step in the optimization process.
def evaluate_final_bound(
    model: Network,
    train_data: tf.data.Dataset,
    num_train_samples: int,
    prior_mean: List[tf.Tensor],
    log_prior_std_final: float,
    mc_samples: int = 150000,
    delta: float = 0.025,
    delta_prime: float = 0.01
) -> Dict[str, float]:
    """
    Evaluates the final, rigorous PAC-Bayes bound using Monte Carlo estimation.
    This implements the logic from Section 3.3 of the paper.
    """
    print(f"\nEvaluating final bound with {mc_samples} Monte Carlo samples...")
    full_train_ds = train_data.batch(num_train_samples)
    x_train_full, y_train_full = next(iter(full_train_ds))
    
    @tf.function()
    def _run_mc_estimation(model, x, y, mc_samples_tensor):
        # --- Define loop variables and constants ---
        i = tf.constant(0, dtype=tf.int32)
        cumulative_accuracy = tf.constant(0.0, dtype=tf.float32)
        print_interval = tf.constant(10000, dtype=tf.int32)
        

        def cond(i, cum_acc):
            return i < mc_samples_tensor

        # --- Define the loop body ---
        def body(i, new_cum_acc):
            # Perform one forward pass and update cumulative accuracy
            logits = model.forward(x, use_posterior=True)
            acc = _binary_accuracy(y, logits)
            # Define a function for the true case that prints AND returns the correct type
            def print_and_return_op():
                op = tf.print("Monte Carlo Estimation Step:", i + 1, "/", mc_samples_tensor)
                # Use a control dependency to ensure the print op runs before returning
                with tf.control_dependencies([op]):
                    return tf.constant(0, dtype=tf.int32)
            
            # Print progress periodically
            tf.cond(
                tf.equal((i + 1) % print_interval, 0),
                print_and_return_op, # Use the new function for the true case
                lambda: tf.constant(0, dtype=tf.int32) # The false case is unchanged
            )

            return i + 1, new_cum_acc + acc

        # --- Run the while loop ---
        final_i, final_cum_acc = tf.while_loop(
            cond, body,
            loop_vars=[i, cumulative_accuracy]
        )
        
        # Calculate final error based on the number of steps actually run
        final_error = 1.0 - (final_cum_acc / tf.cast(final_i, tf.float32))
        return final_error, final_i


    # --- Execute the compiled function ---
    mc_samples_as_tensor = tf.constant(mc_samples, dtype=tf.int32)
    snn_empirical_error, samples_run = _run_mc_estimation(model, x_train_full, y_train_full, mc_samples_as_tensor)
    print(f"Final Monte Carlo estimate of SNN error is {snn_empirical_error.numpy():.4f} after {samples_run.numpy()} samples.")

    # --- Step B: Bound the empirical error using sample convergence ---
    complexity_term_1 = tf.math.log(2.0 / delta_prime) / mc_samples
    bounded_empirical_error = _kl_inverse(snn_empirical_error, complexity_term_1.numpy())

    # --- Step C: Calculate the final PAC-Bayes bound ---
    prior_std_final = tf.exp(log_prior_std_final)
    kl_final = model.kl_divergence(prior_mean, prior_std_final).numpy()
    
    b, c = 100.0, 0.1
    lambda_final = tf.square(prior_std_final)
    epsilon = 1e-12
    lambda_val_clipped = tf.clip_by_value(lambda_final, epsilon, c - epsilon)

    inner_log = tf.math.log(c / lambda_val_clipped)
    safe_argument = tf.maximum(b * inner_log, 1e-30)
    union_bound_term = 2 * tf.math.log(safe_argument)
    
    # log_term = tf.math.log((np.pi**2 * tf.sqrt(tf.cast(num_train_samples, tf.float32))) / (3 * delta)) # Maurer 2004
    log_term = tf.math.log((np.pi**2 * tf.cast(num_train_samples, tf.float32)) / (6 * delta)) # Langford and Seeger 2001
    
    # complexity_term_2 = (kl_final + union_bound_term.numpy() + log_term.numpy()) / (num_train_samples) # Maurer 2004
    complexity_term_2 = (kl_final + union_bound_term.numpy() + log_term.numpy()) / (num_train_samples - 1) # Langford and Seeger 2001

    final_pac_bayes_bound = _kl_inverse(bounded_empirical_error, complexity_term_2)

    return {
        "final_pac_bayes_bound": final_pac_bayes_bound,
        "snn_empirical_error": snn_empirical_error,
        "bounded_empirical_error": bounded_empirical_error,
        "final_kl_divergence": kl_final
    }
