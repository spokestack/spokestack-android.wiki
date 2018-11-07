## Spokestack Wakeword Detection
The wakeword detection component in spokestack is responsible for detecting utterances of any of a set of keyword phrases in soft real time in an Android application. Its interface is the same as the current Voice Activity Detector (VAD) module, so that wakeword detection can be plugged into a speech pipeline transparently.

### Model
The wakeword detector uses a pretrained tensorflow model to process audio samples and detect keyword phrases. The model is a multi-class classifier that outputs a set of posterior probabilities for each possible word in the wakeword model. The architecture of the tensorflow model is opaque to the wakeword detection component and may vary across models, although it must be constrained to be compatible with [tflite](https://www.tensorflow.org/lite/) and [core.ml](https://developer.apple.com/documentation/coreml).

For example, consider the following keyword phrases:

* hey google
* okay google

This model would have 4 output classes: `<null>`, `hey`, `okay`, and `google`. A vector of softmax posteriors for these classes are output during every inference pass, so an example output would be the following. Note that the posteriors sum to a total probability of 1. Note that these are noisy raw posteriors, which must be smoothed by the wakeword detector as described later.

```[0.70, 0.20, 0.05, 0.05]```

|offset|class|posterior|
|-|-|-|
|0|`<null>`|0.70|
|1|`hey`|0.20|
|2|`okay`|0.05|
|3|`google`|0.05|

The input to this model is an asymmetric sliding window of [mel-filtered](https://en.wikipedia.org/wiki/Mel_scale) spectral frames. This input is shaped [`time`, `freq`], where `time` is the number of past/future frames in the sliding window and `freq` is the number of components in the mel filterbank.
