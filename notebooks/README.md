Notebooks (run in order; settings are fixed in ../DECISIONS.md):
1. 01_explore_data.ipynb     distribution, regimes, negative funding, autocorrelation
2. 02_backtest.ipynb         each threshold and the benchmark, with and without costs, drawdowns
3. 03_validation.ipynb       walk-forward, block bootstrap, Bayesian mean, deflated Sharpe

Re-run all three from this folder:

    jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
