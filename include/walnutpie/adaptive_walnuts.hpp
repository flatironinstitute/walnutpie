#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <random>
#include <utility>

#include <Eigen/Dense>

#include "walnutpie/adam.hpp"
#include "walnutpie/concepts.hpp"
#include "walnutpie/config.hpp"
#include "walnutpie/online_moments.hpp"
#include "walnutpie/util.hpp"
#include "walnutpie/walnuts.hpp"

namespace walnutpie::detail {

/**
 * @brief A mass matrix estimator based on exponentially discounted draws
 * and scores (gradients of log densities).
 */
class MassEstimator {
 public:
  /**
   * @brief Construct a mass matrix estimator with the specified configuration,
   * at the specified initial position and gradient of the log density at the
   * position.
   *
   * The estimator observes positions and their gradients at given iterations
   * with the function `observe()`. At each step, the discount factor for
   * discounting past draws the online moment estimators is set to
   * ```
   * discount_factor = 1 - 1 / (iter_offset + iter)
   * ```
   * where `iter_offset` is the offset specified in the configuration and `iter`
   * is the iteration number for the observation.
   *
   * The initial estimate is additively smoothed by multiplying by one
   * minus the additive smoothing and adding the additive smoothing.
   *
   * The final estimate for the inverse mass matrix is given by the
   * geometric mean of the variance of the scores (the inverse
   * variance estimator) and the inverse variance of the draws (the
   * variance estimator).
   *
   * The warmup configuration is copied and elements of the initial
   * chain configuration are copied.
   *
   * @param[in] warmup_cfg The warmup configuration.
   * @param[in] init_cfg The initialization configuration.
   * @throw std::invalid_argument If the position and gradient are not the same
   * size.
   */
  MassEstimator(const WarmupConfig& warmup_cfg, const InitChainConfig& init_cfg)
      : warmup_cfg_(warmup_cfg) {
    Eigen::VectorXd zero = Eigen::VectorXd::Zero(init_cfg.position().size());
    score_var_estimator_ =
        OnlineMoments(warmup_cfg.mass_init_count(), zero, init_cfg.mass());
    draw_var_estimator_ =
        OnlineMoments(warmup_cfg.mass_init_count(), zero,
                      init_cfg.mass().array().inverse().matrix());
  }

  /**
   * @brief Update the estimate for the specified iteration with the
   * observation and gradient.
   *
   * @param[in] theta The position observed.
   * @param[in] grad The gradient of the log density at the position.
   * @param[in] iteration The iteration number.
   * @pre theta.size() = grad.size()
   * @pre iteration >= 0
   */
  void observe(const Eigen::VectorXd& theta, const Eigen::VectorXd& grad,
               std::size_t iteration) {
    // double numerator = iteration > 100
    //   ? 1.0
    //   : ( iteration > 50
    // 	  ? 2.0
    // 	  : 3.0 );

    // double discount_factor = 1 - 1 / (warmup_cfg_.mass_init_count()
    // + static_cast<double>(iteration));

    // the following scheme ignores mass_init_count(); discount_factor really (1 - discount)
    double discount_factor = 1.0;
    if (iteration < 10) {
      discount_factor = 0.7;
    } else if (iteration < 20) {
      discount_factor = 0.7;
    } else if (iteration < 50) {
      discount_factor = 0.8;
    } else if (iteration < 100) {
      discount_factor = 0.9;
    } else if (iteration < 200) {
      discount_factor = 0.95;
    }
    draw_var_estimator_.discount_observe(discount_factor, theta);
    score_var_estimator_.discount_observe(discount_factor, grad);
  }

  /**
   * @brief Return an estimate of the inverse mass matrix. The result
   * is the geometric average of the variance of the draws and the
   * inverse variance of the scores.
   *
   * @return The inverse mass matrix estimate.
   */
  Eigen::VectorXd inv_mass_estimate() const {
    return  (draw_var_estimator_.variance().array()
	     / score_var_estimator_.variance().array())
      .sqrt()
      .matrix()
      .cwiseMax(1e-10)
      .cwiseMin(1e10);
  }

 private:
  /** The warmup configuration for adaptive Walnutpie. */
  WarmupConfig warmup_cfg_;

  /** The online variance estimator for draws. */
  OnlineMoments draw_var_estimator_;

  /** The online inverse variance estimator for scores. */
  OnlineMoments score_var_estimator_;
};

/**
 * @brief The adaptation handler for the minimum number of micro steps
 * per macro step.
 *
 * After being constructed with a target number of macro steps, this
 * class is given observations of the number of micro steps taken and
 * adjusts the minimum number of micro steps per macro step in order
 * to achieve the target expected number of macro steps historically.
 * There is slight regularization of a single observation at depth 2,
 * but otherwise it just uses the floor of an average and thus rounds
 * down.
 */
class MinMicroStepsAdaptHandler {
 public:
  /**
   * Construct a minimum number of micro steps per macro step handler.
   *
   * @param[in] target_macro_steps Target number of expected macro steps.
   * @param[in] min_micro_steps The minimum number of micro steps to return.
   */
  MinMicroStepsAdaptHandler(double target_macro_steps,
                            std::size_t min_micro_steps)
      : target_macro_steps_(target_macro_steps),
        min_micro_steps_(min_micro_steps),
        total_macro_steps_(2.0),
        count_(1.0) {}

  /**
   * @brief Observe the specified number of macro steps in a Nuts trajectory.
   *
   * @param[in] macro_steps The number of macro steps used in a trajectory.
   */
  void observe(std::size_t macro_steps) {
    total_macro_steps_ += static_cast<double>(macro_steps);
    ++count_;
  }

  /**
   * @brief Return the estimated minimum number of micro steps.
   *
   * This estimate is designed to achieve the expected number of macro steps
   * per iteration.
   *
   * @return The minimum number of micro steps to use per macro step.
   */
  std::size_t min_micro_steps() const noexcept {
    double mean_micro = total_macro_steps_ / count_;
    double min_micro_steps = mean_micro / target_macro_steps_;
    return std::max(min_micro_steps_,
                    static_cast<std::size_t>(std::lround(min_micro_steps)));
  }

 private:
  const double target_macro_steps_;
  const std::size_t min_micro_steps_;
  double total_macro_steps_;
  double count_;
};

}  // namespace walnutpie::detail

namespace walnutpie {

/**
 * @brief The adaptive Walnuts sampler.
 *
 * The adaptive Walnuts sampler is configured in the constructor, then
 * provides a functor method `operator()()` for returning the next
 * state in warmup. Warmup re-estimates step size and mass matrix
 * each iteration, exponentially discounting the past. The first
 * `greedy_iterations_` warmup transitions run without Metropolis
 * corrections to move quickly toward the typical set (see
 * `detail::transition_w()`); later ones are target-invariant so that the
 * step size and mass matrix are tuned to the target rather than to the
 * greedy kernel's stationary distribution.
 *
 * @tparam F Type of log density/gradient function.
 * @tparam RNG Type of base random number generator.
 * @tparam Handler Type of adaptation and sampling event handler.
 */
template <LogpGrad F, std::uniform_random_bit_generator RNG, ChainHandler H>
class AdaptiveWalnuts {
 public:
  /**
   * @brief Construct an adaptive Walnuts sampler.
   *
   * The sampler copies the configuration values it needs. It holds the
   * random number generator, event handler, and log density/gradient
   * function by reference.
   *
   * @param[in,out] rng The base random number generator.
   * @param[in,out] handler Event handler for adaptation and sampling.
   * @param[in] logp_grad The target log density and gradient function.
   * @param[in] init_chain_cfg The initialization configuration for a single
   * chain.
   * @param[in] warmup_cfg The warmup configuration.
   * @param[in] sampling_cfg The sampling configuration.
   */
  AdaptiveWalnuts(RNG& rng, H& handler, const F& logp_grad,
                  const InitChainConfig& init_chain_cfg,
                  const WarmupConfig& warmup_cfg,
                  const SamplingConfig& sampling_cfg)
      : sampling_cfg_(sampling_cfg),
        rand_(rng),
        handler_(handler),
        logp_grad_(logp_grad, handler),
        theta_(init_chain_cfg.position()),
        iteration_(0),
        adam_(init_chain_cfg.step_size(), warmup_cfg.step_accept_rate_target(),
              warmup_cfg.step_learning_rate(), warmup_cfg.step_gradient_decay(),
              warmup_cfg.step_sq_gradient_decay(),
              warmup_cfg.step_stabilization(),
              warmup_cfg.step_learn_rate_decay()),
        mass_estimator_(warmup_cfg, init_chain_cfg),
        min_micro_estimator_(warmup_cfg.max_macro_steps_target(),
                             sampling_cfg.min_micro_steps()) {
    logp_grad_(theta_, logp_, grad_);
  }

  /**
   * @brief Generate the next state for adaptation and the handler.
   *
   * This method should be called a number of time equal to the number
   * of warmup iterations desired. These warmup draws are *not* from a
   * homogeneous, target-invariant Markov chain and are not valid for
   * inference. After
   * warmup, call `sampler()` to return a sampler that fixes the
   * tuning parameters and provides a proper Markov chain.
   */
  void operator()() {
    Eigen::VectorXd inv_mass = mass_estimator_.inv_mass_estimate();
    Eigen::VectorXd chol_mass = inv_mass.array().inverse().sqrt().matrix();
    std::size_t depth;
    theta_ =
        transition_w(rand_, logp_grad_, inv_mass, chol_mass, adam_.step_size(),
                     sampling_cfg_.max_trajectory_doublings(),
                     5, // sampling_cfg_.max_step_halvings(),  // 5 good
                     min_micro_estimator_.min_micro_steps(),
                     0.5, // sampling_cfg_.max_hamiltonian_error(),  // 0.5 good
		     std::move(theta_),
                     depth, grad_, logp_, adam_, iteration_,
                     /* metropolis = */ iteration_ >= greedy_iterations_);
    mass_estimator_.observe(theta_, grad_, iteration_);
    min_micro_estimator_.observe(1 << depth);
    handler_.get().on_warmup(theta_, logp_, step_size(), inv_mass);
    ++iteration_;
  }

  /**
   * @brief Return a Walnuts sampler with the current tuning parameter
   * estimates.
   *
   * The returned sampler forms a proper Markov chain. The method passes
   * along the compound random number generator and log density function and
   * is hence not marked `const`.
   *
   * @return The Walnuts sampler with current tuning parameter estimates.
   */
  WalnutsSampler<F, RNG, H> sampler() {
    handler_.get().on_warmup_complete(step_size(), inv_mass());
    return WalnutsSampler<F, RNG, H>(
        rand_.rng(), handler_, logp_grad_.logp_grad_, theta_, inv_mass(),
        step_size(), sampling_cfg_.max_trajectory_doublings(),
        sampling_cfg_.max_step_halvings(),
        min_micro_estimator_.min_micro_steps(),
        sampling_cfg_.max_hamiltonian_error(),
	/* metropolis = */ true);
  }

  /**
   * @brief Return the diagonal of the diagonal inverse mass matrix.
   *
   * @return The diagonal of the inverse mass matrix.
   */
  Eigen::VectorXd inv_mass() const {
    return mass_estimator_.inv_mass_estimate();
  }

  /**
   * @brief Return the step size.
   *
   * @return The step size.
   */
  double step_size() const { return adam_.step_size(); }

  /**
   * @brief Return the minimum number of micro steps per macro step.
   *
   * @return The minimum number of micro steps per macro step.
   */
  std::size_t min_micro_steps() const {
    return min_micro_estimator_.min_micro_steps();
  }

  /**
   * @brief Return the number of dimensions of the position.
   *
   * @return The number of dimensions.
   */
  std::size_t dim() const noexcept {
    return static_cast<std::size_t>(theta_.size());
  }

  /**
   * @brief Return the natural logarithm of the step size.
   *
   * @return The log of the step size.
   */
  double log_step_size() const noexcept { return std::log(step_size()); }

  /**
   * @brief Return the natural logarithm of the diagonal of the
   * diagonal mass matirx.
   *
   * @return The log of the diagonal of the mass matrix.
   */
  Eigen::VectorXd log_mass() const {
    // equiv. inv_mass().array().inverse().log().matrix();
    return -inv_mass().array().log().matrix();
  }

  /**
   * @brief Return the current iteration.
   *
   * @return The iteration.
   */
  std::size_t iter() const noexcept { return iteration_; }

 private:
  /** The Walnuts sampler configuration. */
  SamplingConfig sampling_cfg_;

  /** The random number generator required for Nuts. */
  detail::Random<RNG> rand_;

  /** The adaptation and sampling event handler. */
  std::reference_wrapper<H> handler_;

  /** The target log density/gradient function. */
  const detail::NoExceptLogpGrad<F, H> logp_grad_;

  /** The current state. */
  Eigen::VectorXd theta_;

  /** The gradient of the log density at `theta_`. */
  Eigen::VectorXd grad_;

  /** The log density at `theta_`. */
  double logp_;

  /** The current iteration. */
  std::size_t iteration_;

  /**
   * The number of initial warmup iterations run without Metropolis
   * corrections; matches the momentum-annealing period in
   * `detail::transition_w()`.
   */
  static constexpr std::size_t greedy_iterations_ = 50;

  /** The Adam optimizer for step size adaptation.
   */
  detail::Adam adam_;

  /** The estimator for the mass matrix. */
  detail::MassEstimator mass_estimator_;

  /** The estimator for the minimum number of micro steps per macro step. */
  detail::MinMicroStepsAdaptHandler min_micro_estimator_;
};

}  // namespace walnutpie
