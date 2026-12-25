# Vetting Kepler Exoplanet Candidates

Can a model tell a planet-like transit signal from a false positive? This project 
classifies Kepler Objects of Interest (KOIs) using their light curves, catalog 
values and physics-based diagnostic tests.

## How this project developed

This took me months, and almost every problem 
taught me something I didn't know before.

### Starting simple

My first model (`Project1st.ipynb`) was a basic
classifier, with no branches and nothing complex.
Later I realized it was only reading the first file of each star, 
while every star had many more. My model had been learning from only a 
small piece of the data, so I changed it to use all the files.


### Scores that looked too good

Even with a basic model and little data, 
I was getting very good scores. After diving into 
how neural networks work,

I learned about overfitting: my model was powerful 
enough, compared to the task, to simply memorize
the data.

I could have made the model smaller, 
but I worried that would hold it back later.
So I tried adding noise, and the overfitting didn't go down. 
At first I thought noise just didn't work. Then after some digging,
I found the mistake was mine. I was adding noise while downloading,
so each star kept its own fixed noise, which made it even easier to recognize,so
I changed it to add fresh noise during training.

I also learned about L2 regularization, which penalizes 
large weights. Using it was one function call,
but the idea behind it (as a concept )was the most complicated of 
the three for me.


### Finding out how much I didn't know

The model was finally behaving, but it did poorly 
on the test. I felt like all my work was just playing around.
so I went for digging.

So after I searched deeper i found Google's AstroNet and NASA's ExoMiner.
Opening their code, I felt how little I knew. They gave their models 
much more than I did. in AstroNet they took a signal both zoomed in and zoomed out.
From ExoMiner I learned about checks like comparing odd and even transits and 
watching the centroid move. I borrowed heavily from both and combined them.

I also made my own memory block, which compares
each local view with learned patterns and 
filters what it recalls. While making it, I found out 
that the idea already existed. 
I had still built my own version of it.

### Doubting my best result

After these changes, the model reached about 90% accuracy. I was happy at first 
and fortunately I got suspicious, so I went through the code line by line. 
I found a simple but critical bug: I was testing the model on stars it had already trained on. 
I separated the data into training, validation and test sets.


### Looking at the data itself

I also wondered whether something was wrong with the data. 
With help from AI to check the stars, I found that my first 
set of 1,000 was about 80% false positives. 
A model could easily score 80% just by saying "false positive" every time. 
I balanced the two classes.

that means accuracy means little if I don't know what is in the data.

### Waiting for stars

Downloading 3,000 stars took about 17 hours. 
Gemini told me about multithreading, 
which cut the time to about a quarter.i was super
happy at first seeing the starsvdownloading 
quickly,But eventually we hit a problem the cell would 
reach 100% and never finish. From what I read,
the server was limiting and locking my many windows. 
so I gave up on that method and saved each star to Google Drive instead.
A first download was no faster, but I didn't have to repeat it every time.

  "a fast solution isn't useful if it doesn't get us to the goal." 
                                  _Nobody_

There was much more than this. My model doesn't rival the big ones, 
but I'm happy with it, and I know far more than when I started.

## Data

- KOI table from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- Kepler long-cadence light curves, downloaded with [lightkurve](https://github.com/lightkurve/lightkurve)
- A balanced sample of up to 2,000 KOIs per class
- Positive class: CONFIRMED or CANDIDATE. Negative class: FALSE POSITIVE

## Method

Each light curve is detrended with a median filter, then folded on the orbital period.

| Input | What it tests |
|---|---|
| Local view (201 bins) | Shape of the transit |
| Global view (2001 bins) | The whole orbit |
| Odd and even transits | Eclipsing binaries with unequal eclipses |
| Phase 0.5 | Secondary eclipses |
| Centroid motion | Light coming from a different source |
| 8 catalog values and 6 diagnostics | Stellar and transit properties |

The network is a multi-branch 1D CNN in Keras, with a learned memory layer on the local branch, trained with focal loss. Its design is inspired by AstroNet and ExoMiner. I compare it with gradient boosting on the 14 tabular features alone.

Data is split about 64/16/20 into training, validation and test sets. All KOIs from one star stay in the same set.

## Results

Test set: 774 KOIs from stars the model never saw during training (361 false positives, 413 confirmed or candidate).

| Model | Test ROC-AUC |
|---|---|
| Neural network | 0.905 |
| Gradient boosting (14 features) | 0.916 |
| Average of both | 0.921 |

The network also reaches PR-AUC 0.911 and accuracy 0.81 at a 0.5 threshold. Accuracy is 0.85 for the shorter half of orbital periods and 0.78 for the longer half.

To check that the ranking of feature sets does not depend on one lucky split, I ran 5-fold cross-validation (grouped by star) with gradient boosting:

| Features | ROC-AUC |
|---|---|
| Catalog values only (8) | 0.909 +/- 0.010 |
| Catalog + my diagnostics (14) | 0.924 +/- 0.008 |
| My diagnostics only (6) | 0.853 +/- 0.016 |

My six diagnostic features add about 0.015 AUC on top of the catalog values.

## Limitations

- Candidates are not confirmed planets, so some positive labels may be wrong.
- Several catalog inputs come from the Kepler pipeline, so this is not vetting from raw light curves alone.
- The sample is balanced, so precision does not reflect how common planets are in a real search.
- On a single test split of this size, differences of about 0.01 AUC (for example network 0.905 vs boosting 0.916) may be noise, so I do not claim one model is better.
- The network does not beat gradient boosting on the tabular features alone, so the light-curve branches add little beyond them so far.
- I have not yet tested whether the memory layer improves results.

## Running it

Open `kepler_vetting.ipynb` in Google Colab and run the cells in order. It saves processed data to Google Drive. The first run downloads light curves and can take many hours.

## Help and tools

_I AI tools to help me with this project mainly
as learning source and to write code faster 
but I can tell the planning and ideas were mine, 
used 'Google colab' to run the code, 
YouTube for tutorials on neural networks_
