Website: http://bugtriage.mybluemix.net/, 

Senthil Mani et al. 

**==> picture [483 x 177] intentionally omitted <==**

**----- Start of picture text -----**<br>
Deep learning<br>based approach<br>Tokenized words unresponsive stop x button pages would never stop …... a regression or not<br>Embedding |P|Word2vec x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 Softmax classifier<br>trained on either<br>Input bug  deep RNN features<br>report W [1] h [1] 0 h [1] 1 h [1] 2 h [1] 3 h [1] 4 h [1] 5 h [1] 6 h [1] 7 h [1] 8 h [1] 9 h [1] 10 h [1] 11 h [1] 12 or<br>Title than : a functionGN toolchain_args should be a scope rather  manually<br>Description overridden in a chromium there On “v8_use_external_startup_data = !is_ios” override override would hold This would mean overwritten via command line.is the default, declared as the if in chromium. for v8_optimized_debug.the user changes :  Can v8_use_external_startup_data be other that  the declared arg cannot There build? hand, the gn arg. a gn arg, which is no logic On  the there one hand, The same as  to not a is true. build is be  Attention  y0h [2] 0 y1h [2] 1 y2h [2] 2 y3h [2] 3 y4h [2] 4 y5h [2] 5 y6h [2] 6 y7h [2] 7 y8h [2] 8 y9h [2] 9 y10h [2] 10 y11h [2] 11 y12h [2] 12 W [2] engineered features<br>mechanism<br>(a) Deep RNN based bug report representation, |D| dimensional Product Merge . ..<br>. .<br>.<br>Traditional  Tokenized words unresponsive stop x button pages would never stop ……. a regression or not<br>manual feature engineering  Vocabulary|V| 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 …... …... 2 0<br>based approach<br>(b) Term frequency based bag of words features, |V| dimensional<br>Bidirectional RNN  with LSTM units<br>**----- End of picture text -----**<br>


**(b) Term frequency based bag of words features, |V| dimensional** 

**Figure 5: Detailed explanation of the working of a deep bidirectional Recurrent Neural Network (RNN) with LSTM units for an example bug report shown in Fig. 1. It can be seen that the deep network has multiple hidden layers, learning a complex hierarchical representation from the input data. As a comparison, tf based bag-of-words (BOW) representation for the same example sentence is also shown.** 

- As the attention mechanism chooses only a few words during classification, the DBRNN-A can learn context representation from really long word sequences. 

- A bidirectional RNN [9] considers the word sequence both in forward direction (first word to last word) and in backward direction (last word to first word) and merges both these representations. Thus, a context of a particular word includes both the previous few words and following few words making the representation more robust. 

For each word, a one-hot | _V_ |-dimensional representation is extracted using the vocabulary[2] , over which a a | _P_ |-dimensional _word2vec_ representation [23] is learnt. As shown in Fig. 5 (a), a DBRNN-A with LSTM units is learnt over this word representation, to obtain a | _D_ |-dimensional feature representation of the entire bug report (title + description). RNN is a sequence network containing a hidden layer with _m_ hidden units, h = {h1, h2, . . . , hm}. The input to the system is a sequence of word representations, x = {x1, x2, . . . , xm}, and produces a sequence of outputs y = {y1, y2, . . . , ym}. Each hidden unit is a state model converting the previous state, _si_ −1 and a word, _xi_ to the next state, _si_ and an output word, _yi_ . The term “recurrent" explains that every hidden unit performs the same function in recurrent fashion, _f_ : { _si_ −1, _xi_ } → { _si_ , _yi_ }. Intuitively, the state _si_ carries the cumulative information of the _i_ previous words observed. The output _ym_ obtained from the last hidden node is a cumulative representation of the entire sentence. For example, consider the tokenized input sentence provided in Fig. 5. When _i_ = 1, _xi_ is the | _P_ |-dimensional _word2vec_ representation of the input word, _unresponsive_ and the previous state _s_ 0 is randomly initialized. Using the LSTM function _f_ , the current state _s_ 1 and the word output _y_ 1 are predicted. Given the next word _stop_ and the current state _s_ 1, the same function _f_ is 

> 2http://www.wildml.com/2015/09/recurrent-neural-networks-tutorial-part-1introduction-to-rnns/ 

used to predict _s_ 2 and _y_ 2. The shared function reduces the number of learnable parameters as well as retains the context from all the words in the sequence. For language modeling or learning sentence representation, the ground truth _yi_ are the next word in the sequence _xi_ +1, that is, upon memorizing the previous words in the sentence the network tries to predict the next word. LSTM function [9] have special purpose built-in memory units to store the context information over longer sentences. 

Further, to selectively remember and learn from the important words in a bug report, an attention model is employed. An attention vector is derived by performing a weighted summation of all the computed outputs, _yi_ , as follows: 

**==> picture [147 x 26] intentionally omitted <==**

Intuitively, _αi_ associates a weight to each word implying the importance of that word for classification. Two different deep RNN based feature model are learnt, one with input word sequence running forward and one with input word sequence running backward. The final representation, _r_ , obtained for a bug report, is provided as follows: 

**==> picture [180 x 26] intentionally omitted <==**

where ⊕ represents concatenation of the vectors. In comparison as shown in Fig. 5 (b), a term frequency based BOW model would produce a | _V_ |-dimensional representation for the same bug report, where _V_ is the size of vocabulary. Typically, the size of | _P_ | is chosen as 300 [23] and the size of _D_ will be less than 4| _P_ | (< 1200) is much smaller than the size of | _V_ |. For example, consider 10, 000 bugs used for training with 250, 000 unique words (| _V_ |). BOW model representation would produce a sparse feature matrix of 

