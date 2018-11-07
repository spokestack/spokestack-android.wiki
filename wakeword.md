## Spokestack Wakeword Detection
The wakeword detection component in spokestack is responsible for detecting utterances of any of a set of keyword phrases in soft real time in an Android application. Its interface is the same as the current Voice Activity Detector (VAD) module, so that wakeword detection can be plugged into a speech pipeline transparently.

### Models
The wakeword detector uses a pretrained tensorflow model to process audio samples and detect keyword phrases. The tensorflow model is a multi-class classifier that outputs a set of posterior probabilities for each possible word in the wakeword model. For example, consider the following keyword phrases:

* hey google
* okay google

This model would have 4 output classes: `<null>`, `hey`, `okay`, and `google`. 
