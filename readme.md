# Replicate Q-learner, Friend-Q, Foe-Q and CE-Q plots for soccer game Experiment
This projects implements soccer game environment, trains multiple agents and plots the Q value differences for state s as defined in Greenwald's and
Keith's Correlated-Q paper 

## Installation
Use the package manager pip to install NumPy, MatPlotLib, and CVXOPT libraries
```bash
pip install numpy
pip install matplotlib
pip install cvxopt
```

## Usage
To generate plot for Q Learner
```python
python  Q_agent.py
```
To generate plot for Friend Q Learner
```python
python  FriendQ.py
```
To generate plot for Foe Q Learner
```python
python  FoeQ.py
```
To generate plot for Correlated-Q Learner
```python
python  CeQ.py
```