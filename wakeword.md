## Spokestack Wakeword Detection
The wakeword detection component in spokestack is responsible for detecting utterances of any of a set of keyword phrases in soft real time in an Android application. Its interface is the same as the current Voice Activity Detector (VAD) module, so that wakeword detection can be plugged into a speech pipeline transparently.

### Model
The wakeword detector uses a pretrained tensorflow model to process audio samples and detect keyword phrases. The model is a multi-class classifier that outputs a set of posterior probabilities for each possible word in the wakeword model. The architecture of the tensorflow model is opaque to the wakeword detection component and may vary across models, although it must be constrained to be compatible with [tflite](https://www.tensorflow.org/lite/) and [core.ml](https://developer.apple.com/documentation/coreml) and fast enough to run in soft real time on all supported devices.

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

The input to this model is an asymmetric sliding window of [mel-filtered](https://en.wikipedia.org/wiki/Mel_scale) spectral frames. This input is shaped [`time`, `freq`], where `time` is the number of past/future frames in the sliding window and `freq` is the number of components in the mel filterbank. These hyperparameters must match in the model and detector configuration.

### Detector
The wakeword detector is responsible for implementing the spokestack trigger interface and using the wakeword model to detect keyword phrases. It receives each frame of audio from the speech pipeline and processes these samples in soft real time to determine whether a keyword phrase was spoken.

#### Voice Activity Detection
First, the wakeword detector must determine whether there is active speech, since the wakeword model is not trained to distinguish speech/non-speech. This is done by using an internal instance of the existing voice activity detector component.

#### Signal Processing
In order to compute the mel spectrogram, the wakeword detector must maintain a sliding window of audio samples (typically 25ms). The wakeword detector then computes the amplitude Short-Time Fourier Transform (STFT) of this sliding window at each frame stride (typically 10ms, 1024 FFT components). The STFT is then multiplied by the mel filterbank matrix to produce a single mel frame that typically contains 40 components for wakeword detection.

These frames are then maintained in an asymmetric sliding window (typically 10 future frames and 30 past frames, creating a 40x40 matrix). The sliding window is then passed to the wakeword model during each frame stride to compute the keyword posteriors.

#### Posterior Smoothing
As mentioned earlier, the outputs of the wakeword model can be noisy and must be smoothed. This is done by maintaining yet another sliding window (typically 30 frames) of the posterior probabilities returned by the model. Smoothing is done by calculating a running mean of the posteriors of each class. The detected class is the argmax of the smoothed posteriors.

A confidence value for the detection can be computed as the geometric mean of the smoothed posteriors. This can be used to threshold the detection if needed.

#### Phrase Detection
The output of the wakeword model/smoothing process is a single detected class. However, most wakeword models will consist of a set of multi-word phrases ("hey google", "okay google"). Therefore, the detector must track the sequence of detected keywords and identify phrase matches as they occur. When a keyphrase has been detected, the wakeword detector fires the `activate` event to trigger the subsequent components in the speech pipeline.
