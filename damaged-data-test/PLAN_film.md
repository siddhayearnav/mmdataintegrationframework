# Plan for the film repeat. Written 28 December 2026, before any film model was trained on damaged data

**Question.** Does damage training help the film model as it helped the sleep model? The design is unchanged. The soft mask is not repeated: it lost on sleep.
**Data.** MM-IMDb, official train and dev films, copies left out as in the original study. Test films are not encoded, scored or looked at.
Dev films are split at random once: half A stops the training, half B compares the models. The published models used all of dev to stop, which favours them slightly.
**Damage, done to the real plot text and poster picture before BERT and the vision transformer read them.**
Training: typos, lost words | pixel noise, blur. One fixed damaged copy per training film, random strength.
Measuring only: wrong words, plot cut short, part of another film's plot | covered area, faded picture, another poster blended in.
Training hits half the films, in one input (70%) or both (30%). "Mixed" measuring hits every film the same way.
**Models, 5 seeds.** Published ours and concat, unchanged. Then ours and concat with damage training, with their published settings and patience 8.
Stopping: average macro-F1 on half A, undamaged and damaged (training types).
**Main score.** Macro-F1 on half B, mixed damage of types never trained on.
**Two comparisons fixed now** (paired bootstrap over films, 10,000 draws, Holm): ours with damage training against (1) published ours, (2) concat with damage training.
**"It repeats" needs** (1) with corrected p below 0.05 and at most 0.01 lost on undamaged films.
