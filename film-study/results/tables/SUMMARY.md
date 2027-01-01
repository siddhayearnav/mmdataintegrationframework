# Film study in plain words

**What was tested.** The same network as in the MOSI and sleep studies, with only the inputs and the last layer changed, had to
name the genres of a film (23 possible, a film can have several) from its plot text and its poster image. Data: MM-IMDb.
15,495 films trained the models, 2,600 chose the settings, and the full official test set of 7,799 films gave the final scores.

**What came out (test set, 5 seeds; macro-F1, higher is better).** Poster alone 0.258, plot text alone 0.539, simple joining 0.561,
our model 0.565.
Using both beats either one alone. **Our model and simple joining are level:** the small gap could be chance.

**What may be claimed**
- Adding the poster to the text helps: our model is +0.026 macro-F1 over text alone (95% interval 0.021 to 0.031), and +0.021
  weighted F1 (0.018 to 0.024). Both hold after correction.
- Text is much the stronger of the two: 0.539 against 0.258 for the poster.
- Attention gives a very small gain in weighted F1 (+0.004, 0.001 to 0.006). On macro-F1 there is no clear difference.
- The model really uses the poster: giving it another film's poster drops macro-F1 from 0.565 to 0.486.
- With every poster missing, our model scores 0.543, about the same as the text-only model (0.539). Simple joining falls to 0.512.
  This is a description of the averages; no significance test was planned for it.

**What may not be claimed**
- That our model beats simple joining here. Macro-F1 +0.004 (-0.000 to +0.008, corrected p = 0.19); weighted F1 +0.001 (p = 0.58).
- That the gate helps. Without it the model scored slightly higher (0.571 against 0.565).
- That our model is best when the text is missing. With no text at all it scores 0.203; the poster-only model scores 0.258.
- That our model is cheaper. An epoch took about 1.4 times as long as simple joining, and it is slower to run.
- That these scores beat published MM-IMDb results. No such comparison was made, and 65 training and validation films were left out here.

**Must be mentioned**
- 65 training and validation films were left out because the same film, plot or poster also appears in another part of the data.
- Prediction averaging scored low (0.392) partly because of how it works: the average of the two chances often
  falls below the fixed 0.5 limit for choosing a genre. It chose 1.5 genres per film, where films really have 2.5. It is not a sign that the poster holds no information.
- The text and image features come from ready-made models (BERT and ViT) that were not trained further. They may have seen some of
  these films in their own training.
- All models were overfitting by their last epoch. Every score uses the epoch that was best on validation.
- The p-values cover the choice of films, not the choice of data split or tuning.
- MM-IMDb states no licence. Cite Arevalo et al. 2017 (arXiv 1702.01992).
- Training times come from a shared machine. The time per epoch of the version without attention was partly measured while the machine
  was less busy, so don't compare it with the others.

**Questions an examiner may ask**
- *Why macro-F1?* Drama has 4,142 test films and Film-Noir 102. Macro-F1 counts every genre the same, so rare ones are not hidden.
- *Where does the poster help most?* Animation (0.484 with text, 0.642 with both) and Film-Noir (0.129 to 0.259): genres you can see.
  For Music, War and Crime the text alone was as good or slightly better.
- *If simple joining is as good, why use attention?* On this data there is no clear reason when both inputs are present. In the
  averages, our model lost less than simple joining when posters were missing.
- *Why did your model beat simple joining on sleep but not here?* These experiments don't prove why. Sleep has three signals recorded
  at the same moments, which gives attention more to line up. That is a guess, not a result.
