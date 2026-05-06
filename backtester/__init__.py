from backtester.engine import (
    Backtester,
    BacktestResult,
    BacktestConfig,
    MultiAssetPortfolio,
    Portfolio,
)
from backtester.event_engine import EventDrivenBacktester
from backtester.synthetic import (
    make_oscillating, make_trending, make_random_walk, run_validation_suite,
    run_scenario_suite, GBMSource, BlockBootstrapSource,
    RegimeSwitchingSource, NoiseInjectionSource, GANSource,
)
from backtester.scorecard import generate_scorecard, generate_options_scorecard
from backtester.optimize import optimize, plot_heatmap
from backtester.distributions import generate_distribution_plots
try:
    from backtester.gan_bridge import make_gan_source
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise

    def make_gan_source(*args, **kwargs):
        raise ModuleNotFoundError(
            "GAN scenarios require torch. Install torch to use make_gan_source()."
        ) from exc

__all__ = [
    "Backtester", "EventDrivenBacktester",
    "BacktestResult", "BacktestConfig", "Portfolio", "MultiAssetPortfolio",
    "make_oscillating", "make_trending", "make_random_walk", "run_validation_suite",
    "run_scenario_suite", "GBMSource", "BlockBootstrapSource",
    "RegimeSwitchingSource", "NoiseInjectionSource", "GANSource",
    "generate_scorecard", "generate_options_scorecard",
    "optimize", "plot_heatmap",
    "generate_distribution_plots",
    "make_gan_source",
]
