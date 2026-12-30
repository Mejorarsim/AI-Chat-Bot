# Intent Classification Chatbot

A small rule and intent based chatbot. A feed forward neural network classifies each message into one of 11 intents, and the bot replies with a response chosen for that intent. It runs in the terminal or in a Tkinter desktop window.

![Chat window](ChatScreen.png)

## How it works

```
User input -> text preprocessing -> neural network -> intent -> response
```

1. **Preprocessing.** Tokenisation and lemmatisation with NLTK.
2. **Features.** A bag of words vector over the training vocabulary.
3. **Model.** A three layer network built with Keras.
4. **Classification.** The predicted intent with a confidence score.
5. **Response.** A random pick from the replies stored for that intent.

### Model

| Layer | Detail |
| --- | --- |
| Input | Bag of words vector, 112 features |
| Hidden 1 | 128 units, ReLU, dropout 0.5 |
| Hidden 2 | 64 units, ReLU, dropout 0.5 |
| Output | 11 units, softmax |

Trained with SGD (learning rate 0.01, Nesterov momentum 0.9) and categorical cross entropy.

### Intents

`greeting`, `goodbye`, `thanks`, `about`, `weather`, `time`, `help`, `joke`, `name`, `age`, `compliment`

The patterns and responses for each intent are in `intents.json`. Edit that file and retrain to change what the bot understands.

## Results

| Metric | Value |
| --- | --- |
| Training accuracy | 98.0% |
| Training loss | 0.0791 |
| Training patterns | 98 |
| Vocabulary | 112 words |
| Average response time | 0.048 seconds |

The accuracy is measured on the training patterns. There is no separate test set, so it shows the model has learned its 98 examples, not how well it generalises.

![Training accuracy](Accuracystats.png)
![Training plots](trainingplots.png)

## Files

| File | Purpose |
| --- | --- |
| `complete_chatbot_spyder.py` | The chatbot: training, terminal chat, GUI and testing |
| `install_dependencies.py` | Installs the required packages |
| `intents.json` | Training patterns and responses |
| `chatbot_model.h5` | The trained model |
| `words.pkl`, `classes.pkl` | Vocabulary and intent labels |
| `Chat_Bot Walkthrough.mp4` | A short demo video |

## Run it

```bash
git clone https://github.com/Mejorarsim/AI-Chat-Bot.git
cd AI-Chat-Bot
pip install tensorflow nltk matplotlib numpy
python complete_chatbot_spyder.py
```

The script opens a menu where you can chat in the terminal, open the GUI, run the test messages or view the training plots.

![Terminal chat](TestChat.png)

## Troubleshooting

- **NLTK data missing.** Run `nltk.download('punkt')` and `nltk.download('wordnet')` once.
- **GUI does not open.** Check Tkinter with `python -c "import tkinter"`.
- **Optimizer import error.** The script uses the legacy Keras SGD optimizer, which needs a TensorFlow version that still ships `tensorflow.keras.optimizers.legacy`.

## Author

Simran Garg, [github.com/Mejorarsim](https://github.com/Mejorarsim)
