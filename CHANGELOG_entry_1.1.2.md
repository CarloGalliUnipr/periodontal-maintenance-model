## 1.1.2 (18 Dec 2026)
- scripts/x33.py and results/Experiment_33_Review_Checks_EXPORT.zip: Experiment 33, checks requested in review.
  33A full-model recovery band and tipping at p_I (240 sets, eps 0.001/0.003/0.01); 33B how the gradual host reaches its
  post-treatment 100-recall loss threshold; 33C sites not maintained with the disease phase started at its inflamed
  equilibrium (D0 = 0, 0.05, 0.1), against the Experiment 24D induction; 33D reference trajectories; 33E instant-host fold
  and recall numbers; 33G exposure dependence of 33B (0.1%, 1%, 5% above each threshold). 33A samples one start strictly
  inside each recovery band and also gives the tipping start with damage switched off. Runs in about 15 min on 2 cores;
  imports x32.py unchanged.
- scripts/make_figures_theory.py: sharper panel titles throughout; Fig. 5A marks the full-model tipping start and labels
  A_s as a fixed-D boundary; Fig. S15A uses Experiment 33C; Fig. S16 gains panels D-F (F with plaque offsets) and, in C, the full-model tipping start with damage on and off.
- scripts/prepare_figure_data.py: unpacks e33.
Usage unchanged: python -I prepare_figure_data.py figure_data; python make_figures_theory.py figure_data figures_theory
