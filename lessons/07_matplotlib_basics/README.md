# 07 Matplotlib Basics

## Concept Overview

Matplotlib helps you inspect data and model behavior. This lesson focuses on figure/axis
objects, line plots, scatter plots, bars, histograms, subplots, labels, legends, saving
figures, confusion matrices, and training curves.

## Why This Matters In Real ML/Backend Projects

Plots catch problems that metrics can hide: class imbalance, skewed features, bad residuals,
training divergence, and validation gaps.

## Key Vocabulary

- figure
- axes
- histogram
- scatter plot
- legend
- subplot
- confusion matrix

## Step-By-Step Walkthrough

1. Create `fig, ax = plt.subplots()`.
2. Plot one distribution.
3. Add labels and title.
4. Plot train vs validation loss.
5. Save the figure.

## Common Mistakes

- Saving a blank figure.
- Forgetting axis labels.
- Creating unreadable plots with too many categories.
- Mixing `plt.*` and axis methods without intention.

## Exercises List

- Plot feature distributions.
- Plot grouped Pandas results.
- Plot model accuracy over epochs.
- Plot a confusion matrix image.
- Plot train vs validation loss.

## Expected Learning Outcomes

- You can build simple diagnostic figures.
- You can use the figure/axis API.
- You can save plots for project outputs.

## Recommended Follow-Up Mini-Project

`mini_projects/03_matplotlib_exploratory_dashboard`

