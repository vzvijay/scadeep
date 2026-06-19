Website: http://bugtriage.mybluemix.net/, 

Senthil Mani et al. 

## **1.1 Motivating Example** 

Consider a labeled bug report example shown in Fig. 2. The bagof-words (BOW) feature representation of the bug report creates a boolean array marking true (or term-frequency) for each vocabulary word in the bug report [2]. During training, a classifier will learn this representation to the corresponding class label _brettw@chromium.org_ . For the given two testing examples shown in Fig. 3, the actual fixer of first example, with bug id 634446, is _brettw@chromium.org_ while the second example bug with id 616034 was fixed by _machenb...@chromium.org_ . However, based on BOW features there are 12 words common between testing report#1 and the train report, while there are 21 words common between testing report#2 and the train report. Hence, a BOW model mis-classifies that the testing bug report#2 with id 616034 should be fixed by _brettw@chromium.org_ . The reasons for the mis-classification are: (i) BOW feature model considers the sentence as a bag-of-words loosing the ordering (context) of words, and (ii) the semantic similarity between synonymous words in the sentence are not considered. Even though a bag-of-n-grams model considers a small context of word ordering, they suffer from high dimensionality and sparse data [12]. The semantic similarity between word tokens can be learnt using a skip-gram based neural network model called _word2vec_ [22]. This model relies on distributional hypothesis which claims that words that appear in the same context in the sentence share a semantic meaning. Ye et al., [34] built a shared word representation using _word2vec_ for word tokens present in code language and word tokens present in descriptive language. The main disadvantage of _word2vec_ is that it learns a semantic representation of individual word tokens, however, does not consider a sequence of word tokens such as a sentence. An extension of _word2vec_ called _paragraph vector_ [19] considers the ordering of words, but only for a small context. 

The rest of the paper is organized as follows: section 2 highlights the main research questions addressed in this research work and the key contributions, section 3 details the proposed approach including the deep learning algorithm and the classifier, section 4 talks about the experimental data collected in this research, section 5 discuss our experimental results and analysis, section 6 discusses some of the threats to validate our claims, section 7 talks about other applications that can be addressed using the proposed feature learning algorithm, section 8 explains about some closely related work and section 9 concludes our work with some future directions. 

## **2 RESEARCH CONTRIBUTIONS** 

Learning semantic representation from large pieces of text (such as in description of bug reports), preserving the order of words, is a challenging research problem. Thus, we propose a deep learning technique, which will learn a succinct fixed-length representation of a bug report content in an unsupervised fashion ie., the representation will be learnt directly using the data without the need for manual feature engineering. The main research questions (RQ) that we are trying address in this research paper are as follows: 

- (1) **RQ1** : Is it feasible to perform automated bug triaging using deep learning? 

||**Bug report #1to be triaged**<br>**: **634446<br>**Fixed by**:<br> brettw@chromium.org<br>**Title**:<br>GN toolchain_args<br>should be a scope<br>rather<br>than<br>a function<br>**Description**:Currently in<br>a toolchain args overrides are:<br>toolchain_args() {<br>foo = 1<br>bar = "baz" }<br>We're transitioning<br>this to be<br>a scope type:<br>toolchain_args = {<br>foo = 1<br>bar = "baz"}<br>which will allow<br>the gcc_toolchain template<br>to forward values from<br>the invoker<br>without<br>it having<br>to know about all build args ever overridden in<br>the<br>entire build.|
|---|---|
||**Bug report #2to be triaged**<br>**: **616034<br>**Fixed by**:<br> machenb...@chromium.org<br>**Title**:<br>GN toolchain_args<br>should<br>be<br>a scope<br>rather than<br>a function<br>**Description**:Can v8_use_external_startup_data be overridden in a chromium<br>build?<br>On<br>the<br>one hand,<br>there<br>is<br>the default, declared as<br>a gn arg, which<br>is true.<br>On<br>the other hand,<br>there<br>is “v8_use_external_startup_data = !is_ios”<br>as<br>a<br>build<br>override<br>in chromium.<br>There<br>is no logic<br>to not override<br>if<br>the user changes<br>the gn<br>arg.<br>The same would hold<br>for v8_optimized_debug.<br>This would mean<br>that<br>the declared arg cannot<br>be overwritten via command line.|



**Figure 3: Two example bug reports from Google Chromium bug repository for which a suitable developer has to be predicted. By ground truth, bug report #1 was fixed by the same developer as in the training instance. However, the BOW feature of bug report #2 is more similar to the training instance than the bug report #1. The overlapping words with the training bug are highlighted.** 

- (2) **RQ2** : How does the unsupervised feature engineering approach perform, compared to traditional feature engineering approaches? 

- (3) **RQ3** : Is there an effect on the number of training samples per class on the performance of the classifier? 

- (4) **RQ4** : What is the effect of using only the title (or summary) of the bug report in performing triaging compared with the using the description as well ? 

- (5) **RQ5** : Is transfer learning effective using deep learning, where the deep learning model is trained using one dataset and used to perform triaging in another dataset? 

Recently, recurrent neural network (RNN) based deep learning algorithms have revolutionized the concept of word sequence representation and have shown promising breakthroughs in many applications such as language modeling and machine translation. Lam et al. [17] used deep neural network (DNN) with rSVM to learn a common representation between source code and the bug reports and used it for effective bug localization. White et al., [30] provided a broad perspective on how deep learning can be used in software repositories to solve some challenging problems. The main contributions of this research are summarized as follows: 

- A novel bug report representation approach is proposed using DBRNN-A: Deep Bidirectional Recurrent Neural Network with Attention mechanism and with Long Short-Term Memory units (LSTM) [24]. The proposed deep algorithm algorithm is capable of remembering the context over a long sequence of words. 

