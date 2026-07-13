# HMM POS Tagger With A Real Dataset

This project explains Hidden Markov Models through a real NLP task:
**Part-of-Speech Tagging** on the Universal Dependencies English Web Treebank
dataset.

final ACCURACY:

![](./assets/baseline_vs_hmm_accuracy.png)

## 1. Problem

The input is a sentence made of tokens:

```text
Google released a new operating system .
```

The output is one part-of-speech tag for each token:

```text
Google/PROPN released/VERB a/DET new/ADJ operating/NOUN system/NOUN ./PUNCT
```

In HMM terms:

- Observations: the tokens in the sentence.
- Hidden states: UPOS tags such as `NOUN`, `VERB`, `PROPN`, `DET`, `PUNCT`.
- Training data: sentences with gold POS tags.
- Inference: Viterbi decoding finds the most likely tag sequence.

## 2. Mathematical Notation

Assume a sentence has length `T`.

Observation sequence:

```math
X = (x_1, x_2, \ldots, x_T)
```

Here, `x_t` is the token at position `t`.

Hidden-state sequence:

```math
Y = (y_1, y_2, \ldots, y_T)
```

Here, `y_t` is the POS tag for token `x_t`.

State space:

```math
\mathcal{S}
= \{\text{ADJ}, \text{ADP}, \text{ADV}, \text{AUX}, \text{CCONJ},
\text{DET}, \text{INTJ}, \text{NOUN}, \text{NUM}, \text{PART},
\text{PRON}, \text{PROPN}, \text{PUNCT}, \text{SCONJ}, \text{SYM},
\text{VERB}, \text{X}\}
```

The inference problem is:

```math
\hat{y}
= \arg\max_y P(Y = y \mid X = x)
```

Because `P(X = x)` is constant for every candidate tag sequence `y`, this is
equivalent to:

```math
\hat{y}
= \arg\max_y P(Y = y, X = x)
```

## 3. Three HMM Components

The HMM in the notebook learns three groups of probabilities.

Start probability:

```math
\pi_j = P(y_1 = j)
```

This is the probability that a sentence starts with tag `j`.

Transition probability:

```math
A_{ij}
= P(y_t = j \mid y_{t-1} = i)
```

This is the probability that tag `j` follows tag `i`.

Examples:

```math
P(\text{NOUN} \mid \text{DET})
```

```math
P(\text{VERB} \mid \text{PRON})
```

```math
P(\text{PUNCT} \mid \text{NOUN})
```

Emission probability:

```math
B_j(w)
= P(x_t = w \mid y_t = j)
```

This is the probability of observing token `w` when the hidden state is tag
`j`.

Examples:

```math
P(\text{"the"} \mid \text{DET})
```

```math
P(\text{"Google"} \mid \text{PROPN})
```

```math
P(\text{"released"} \mid \text{VERB})
```

## 4. Joint Probability Formula

The HMM makes two core assumptions:

- The current tag depends only on the previous tag.
- The current token depends only on the current tag.

Therefore:

```math
P(Y, X)
= P(y_1)P(x_1 \mid y_1)
\prod_{t=2}^{T} P(y_t \mid y_{t-1})P(x_t \mid y_t)
```

Using `pi`, `A`, and `B`:

```math
P(Y, X)
= \pi_{y_1} B_{y_1}(x_1)
\prod_{t=2}^{T} A_{y_{t-1}, y_t} B_{y_t}(x_t)
```

This is the central formula of the model. Viterbi is the efficient algorithm
for finding the tag sequence `Y` that maximizes this probability.

## 5. Supervised Training

Because the dataset already contains gold POS tags, the HMM is trained by
counting events in the training set.

Definitions:

- `C_start(j)`: number of sentences that start with tag `j`
- `C_trans(i, j)`: number of times tag `i` is immediately followed by tag `j`
- `C_emit(j, w)`: number of times tag `j` emits token or signature `w`
- `C_tag(j)`: total number of tokens tagged as `j`
- `N`: number of training sentences
- `|S|`: number of POS tags
- `|V|`: number of emission symbols after unknown-word handling

Start probability with smoothing:

```math
\pi_j
= \frac{C_{\text{start}}(j) + \alpha}
       {N + \alpha |\mathcal{S}|}
```

Transition probability:

```math
A_{ij}
= \frac{C_{\text{trans}}(i, j) + \alpha}
       {\sum_{k \in \mathcal{S}} C_{\text{trans}}(i, k)
        + \alpha |\mathcal{S}|}
```

Emission probability:

```math
B_j(w)
= \frac{C_{\text{emit}}(j, w) + \beta}
       {C_{\text{tag}}(j) + \beta |\mathcal{V}|}
```

In the notebook:

```math
\alpha = \text{transition\_alpha}
```

```math
\beta = \text{emission\_alpha}
```

Smoothing prevents unseen transitions or emissions from receiving probability
zero.

## 6. Unknown Words

If the test set contains a token that never appeared in the training set, the
model cannot directly estimate `P(word | tag)` from counts.

The notebook handles this with a signature function:

```math
\phi(w) = \text{signature}(w)
```

Examples:

```text
GoogleOS    -> __INIT_CAP__
2026        -> __HAS_DIGIT__
well-known  -> __HAS_HYPHEN__
running     -> __SUF_ING__
quickly     -> __SUF_LY__
```

The practical emission probability becomes:

```math
B_j(\phi(x_t))
= P(\phi(x_t) \mid y_t = j)
```

This lets the model learn general patterns:

- Capitalized unknown words are often `PROPN`.
- Words ending in `-ly` are often `ADV`.
- Words containing digits are often `NUM`.

## 7. Viterbi Decoding

The notebook uses log probabilities to avoid multiplying many tiny numbers.

Definitions:

```math
\delta_t(j)
= \text{best log probability of a tag path ending in tag } j
\text{ at position } t
```

```math
\psi_t(j)
= \text{best previous tag for reaching tag } j
\text{ at position } t
```

Initialization:

```math
\delta_1(j)
= \log \pi_j + \log B_j(\phi(x_1))
```

Recurrence:

```math
\delta_t(j)
= \log B_j(\phi(x_t))
+ \max_{i \in \mathcal{S}}
  \left[\delta_{t-1}(i) + \log A_{ij}\right]
```

Backpointer:

```math
\psi_t(j)
= \arg\max_{i \in \mathcal{S}}
   \left[\delta_{t-1}(i) + \log A_{ij}\right]
```

Termination:

```math
\hat{y}_T
= \arg\max_{j \in \mathcal{S}} \delta_T(j)
```

Then the algorithm follows the `psi` backpointers backward to recover the full
tag sequence:

```math
(\hat{y}_1, \hat{y}_2, \ldots, \hat{y}_T)
```

This is the inference step that turns the HMM into a small AI model: it observes
only the token sequence `X` and predicts the hidden tag sequence `Y`.

## 8. Baseline

The notebook compares HMM against a simple baseline:

```math
\hat{\text{tag}}(w)
= \text{most frequent tag of word } w \text{ in the training set}
```

If `w` never appeared in training:

```math
\hat{\text{tag}}(w)
= \text{most frequent tag in the whole training set}
```

This baseline does not use context. HMM improves on it by using transition
probabilities:

```math
P(y_t \mid y_{t-1})
```

In short:

- The baseline asks: "What tag does this word usually have?"
- The HMM also asks: "Does this tag fit the previous tag?"

## 9. Evaluation Metrics

Token accuracy:

```math
\text{token\_accuracy}
= \frac{\text{number of correctly predicted tokens}}
       {\text{total number of tokens}}
```

Indicator form:

```math
\text{token\_accuracy}
= \frac{\sum_{n=1}^{N_{\text{tokens}}}
          \mathbf{1}[\hat{y}_n = y_n]}
       {N_{\text{tokens}}}
```

Unknown accuracy:

```math
\text{unknown\_accuracy}
= \frac{\text{number of correctly predicted unknown tokens}}
       {\text{total number of unknown tokens}}
```

Sentence accuracy:

```math
\text{sentence\_accuracy}
= \frac{\text{number of fully correct sentences}}
       {\text{total number of sentences}}
```

Sentence accuracy is usually much lower than token accuracy because one wrong
token makes the entire sentence incorrect.

## 10. Dataset

Dataset files:

```text
data/en_ewt-ud-train.conllu
data/en_ewt-ud-dev.conllu
data/en_ewt-ud-test.conllu
```

Sources:

- https://universaldependencies.org/treebanks/en_ewt/index.html
- https://github.com/UniversalDependencies/UD_English-EWT

## 11. Current Result

The executed notebook reports:

```text
baseline token accuracy: 86.16%
HMM token accuracy:      91.83%
HMM unknown accuracy:    71.90%
HMM sentence accuracy:   49.59%
```

The HMM improves clearly over the baseline, especially on unknown tokens. The
main reason is that the HMM does not only learn `word -> tag`; it also learns
the structure of tag sequences through the transition matrix.