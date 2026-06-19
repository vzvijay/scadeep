DeepTriage: Exploring the Effectiveness of Deep Learning for Bug Triaging 

Website: http://bugtriage.mybluemix.net/, 

**==> picture [397 x 152] intentionally omitted <==**

**Figure 4: The flow diagram of the overall proposed algorithm highlighting the important steps.** 

- The untriaged and unsolved bug reports constitute about 70% in an open source bug repository and are usually ignored in the literature [14]. In this research, we provide a mechanism to leverage all the untriaged bugs to learn bug representation model in an unsupervised manner. 

- Experimental data (bug reports) are collected from three open source bug repositories: 3, 83, 104 from Chromium, 3, 14, 388 from Mozilla Core, and 1, 62, 307 from Mozilla Firefox. Performance of the classifiers trained on different traintest splits of datasets [14] [18] are neither comparable nor reproducible. Thus, to enable our research reproducible, the entire dataset along with the exact train test split and the source code of our approach are made publicly available for research purpose[1] . 

- We further study the effectiveness of the proposed bug training in a cross-data testing scenario (transfer learning). By training the model with bugs from Chromium project and re-using the model for triaging bugs in Core and Firefox projects (Mozilla bug repository), the transfer learning ability of the deep learning model is showcased. 

## **3 PROPOSED APPROACH** 

The problem of automated bug triaging of software bug reports is formulated as a supervised classification approach with the input data being the bug summary (title) and the bug description. Fig. 4 highlights the major steps involved the proposed automated bug triaging algorithm and are explained as follows: 

- (1) a bug corpus having title, description, reported time, status, and owner is extracted from an open source bug tracking system, 

- (2) handling the URLs, stack trace, hex code, and the code snippets in the unstructured description requires specialized training of the deep learning model, and hence in this research work, those contents are removed in the preprocessing stage, 

- (3) a set of unique words that occurred for at least _k_ -times in the corpus is extracted as the vocabulary, 

1Made available at: http://bugtriage.mybluemix.net/ 

- (4) the triaged bugs (D2) are used for classifier training and test, while all the untriaged/ open bugs (D1) are used to learn a deep learning model, 

- (5) a deep bidirectional recurrent neural network with attention mechanism technique learns a bug representation considering the combined bug title and description as a sequence of word tokens, 

- (6) the triaged bugs (D2) are split into train and test data with a 10 fold cross validation to remove training bias, 

- (7) feature representation for the training bug reports are extracted using the learnt DB-RNN algorithm, 

- (8) a supervised classifier is trained for performing developer assignment as a part of bug triaging process, 

- (9) feature representation of the testing bugs are then extracted using the learnt deep learning algorithm, 

- (10) using the extracted features and the learnt classifier, a probability score for every potential developer is predicted and the accuracy is computed in the test set. 

The proposed approach varies with the traditional pipeline for automated bug triaging in (i) step 4 where the untriaged bugs (D1) are completely ignored and (ii) the deep learning based bug report representation instead of a bag-of-words representation. Addition of steps 4 and 5, enables to automatically learn a bug report representation from the data itself instead of manual engineering. 

## **3.1 Deep Bidirectional Recurrent Neural Network with Attention (DBRNN-A)** 

The proposed DBRNN-A based feature learning approach, as shown in Fig. 5, have the following key advantages: 

- DBRNN-A can learn sentence representation preserving the order and syntax of words, as well as, retaining the semantic relationship. Long short-term memory (LSTM) cells [13] are used in the hidden layer which have a memory unit that can remember longer word sequences and also can solve the vanishing gradient problem [25]. 

- Intuitively, all the words in the content may not be useful in triaging the bug. To incorporate this, we introduce an attention mechanism [20] which learns to “attend" to only the important words in the bug report during classification. 

