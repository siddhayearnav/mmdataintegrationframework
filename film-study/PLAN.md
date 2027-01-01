# Plan, written before any model was trained on the film data

**Question.** Image only, text only, or both: does the same framework gain from joining a picture with a text?

**Data.** MM-IMDb (Arevalo et al., 2017): about 26,000 films, each with a poster and a plot summary. Task: choose the
film's genres out of 23; a film can have several. Official train, dev and test split. A training or dev film whose plot
or poster is a copy of one in a later split is left out; no test film is removed.

**Features.** Plot: frozen BERT. Poster: frozen vision transformer (ViT-S/32), one vector per square of a 7 x 7 grid.
Neither was trained on this task. No licence is stated for the dataset, so it is used for research and not passed on.

**What is the same as on MOSI and the sleep study.** Encoder, cross-modal attention, masks, gate, modality dropout,
about 260,000 parameters, 8 tuning settings per model, stopping rule (patience 8), 5 seeds.
**What had to change.** The input features, 23 yes/no outputs, the loss (binary cross-entropy), the scores, and two modes, not three.

**Main score.** Macro-F1: the F1 of each genre, averaged. A genre is chosen when its chance is above 0.5; this limit is
never tuned. Macro-F1 also picks settings and best epoch, on dev. Weighted, micro and samples F1 are reported beside it.

**Significance tests, fixed now.** Ours against (a) the best single mode on dev, (b) the best of concat and prediction
averaging on dev, (c) ours without attention. Each on macro-F1 and weighted F1: 6 tests, Holm corrected. Paired bootstrap
over films, 10,000 draws, scores averaged over the 5 seeds.

**Controls.** Posters shuffled between films, and plots shuffled between films. Modes removed at 0/25/50/75/100%.

**Scrambled-labels check.** Passes if the best validation loss stays above 0.97 of the baseline's (the MOSI rule) and the
last epoch ranks genres no better than chance (mean AUC within 0.02 of 0.5). The last epoch is used because the best of
many epochs rewards luck, which the sleep study showed.

**Known limits, stated in advance.** Many plots name the genre's typical words, so text has an advantage. The posters are
shrunk to 224 x 224, so small print is lost. Sequels can sit in different splits. BERT and ViT may have seen some of these
films or posters in their own training.

**Test set.** Opened once, after every model is final. If our model does not win, the paper says so.
