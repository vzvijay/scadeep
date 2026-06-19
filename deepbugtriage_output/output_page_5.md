DeepTriage: Exploring the Effectiveness of Deep Learning for Bug Triaging 

Website: http://bugtriage.mybluemix.net/, 

|**Property**|**Chromium**|**Core**|**Firefox**|
|---|---|---|---|
|Total bugs|383,104|314,388|162,307|
|Bugs for learningfeature|263,936|186,173|138,093|
|Bugs for classifer|118,643|128,215|24,214|
|Vocabularysize |_V_ ||71,575|122,578|57,922|



**Table 1: Summary of the three different bug repositories, Google Chromium, Mozilla Core, and Mozilla Firefox used in our experiments.** 

size 10, 000 × 250, 000, while the proposed DBRNN-A would produce a dense and compact representation with a feature matrix of size 10, 000 × 1, 200. 

The entire deep learning model was implemented in Python using Keras library. To the best of our knowledge, this is the first time a deep sequence learning model has been applied to learn a bug representation and used those features to learn a supervised model for automated software bug triaging. 

## **3.2 Classifying (Triaging) a Bug Report** 

The aim of the supervised classifier is to learn a function, _C_ , that maps a bug feature representation to a set of appropriate developers. Formulating automated bug triaging as a supervised classification problem has been well established in literature [5] [32]. However, it is well understood that a classification is only as good as the quality of features. Hence, the major contribution in this research is to propose a better bug report representation model and to improve the performance of existing classifiers. In this research we use a softmax classifier, a popular choice of classifier along with deep learning [9] [7] [10]. Softmax classifier is a generalization of logistic regression for multiclass classification, taking the features and providing a vector of scores with length equal to the number of the classes. A softmax classifier normalizes these score values and provides an interpretable probability value of the _i_ -th bug report belonging to the class. 

## **4 LARGE SCALE PUBLIC BUG TRIAGE DATASET** 

A huge corpus of bug report data is obtained from three popular open source system : Chromium[3] , Mozilla Core, and Mozilla Firefox[4] and the data collection process is explained in this section. To make this research reproducible, the entire data along with the exact train-test protocol and with source code is made available at: http://bugtriage.mybluemix.net/. 

## **4.1 Data Extraction** 

Bug reports from the Google Chromium project were downloaded for the duration of August 2008 (Bug ID: 2) - July 2016 (Bug ID: 633012). A total of 383,104 bugs where collected with the bug title, description, the bug owner, and the reported time. The developer in the “owner" field is considered as the ground truth triage class for the given bug[5] . Bugs with status as _Verified_ or _Fixed_ , and type as 

> 3https://bugs.chromium.org/p/chromium/issues/list 

> 4https://bugzilla.mozilla.org/ 

> 5https://www.chromium.org/for-testers/bug-reporting-guidelines/ triage-best-practices 

_bug_ , and has a valid ground truth bug owner are used for training and testing the classifier while rest of the bugs are used for learning a bug representation. However, we noticed that there were a total of 11,044 _bug_ reports with status as _Verified_ or _Fixed_ and did not have a valid owner associated. These bugs are considered as open bugs, resulting in a total of 263,936 (68.9%) bug reports are used for deep learning, and 118,643 (31%) bugs are used for the classifier training and testing. 

Data from two popular components from Mozilla bug repository are extracted: Core and Firefox. 314,388 bug reports are extracted from Mozilla Core reported between April 1998 (Bug ID: 91) and June 2016 (Bug ID: 1278040), and 162,307 bug reports are extracted from Mozilla Firefox reported between July 1999 (Bug ID: 10954) and June 2016 (Bug ID: 1278030). The developer in the “Assigned To" is considered as the ground truth triage class during classification. Bug reports with status as _verified fixed_ , _resolved fixed_ , and _closed fixed_ are used for classifier training and testing. However, some of the _fixed_ reports did not have a developer assigned to it, such as, in Core (7219/135434 = 5.33%) and in Firefox (3716/27930 = 13.3%). After ignoring these bugs, a final number of 1, 28, 215 bugs for Core and 24, 214 bugs for Firefox are considered for classifier training and testing. The summary of the datasets is provided in Table 1. 

## **4.2 Data Preprocessing** 

The three datasets are preprocessed independently using the same set of steps and a benchmark protocol is created. For every bug report, the title and description text content of the bug are combined. Preprocessing of the unstructured textual content involves removing URLs, hex code, and stack trace information, and converting all text to lower case letters. Tokenization of words is performed using Stanford’s _NLTK_ package[6] .A vocabulary of all words is constructed using the entire corpus. To remove rarely occurring words and reduce the vocabulary size, usually the top- _F_ frequent words are considered or only those words occurring with a minimum frequency are considered [34]. For the extracted data, we experimentally observed that a minimum word frequency of 5 provided a good trade-off between the vocabulary size and performance. 

## **4.3 Training Data for Deep Learning** 

In our data split mechanism, the classifier testing data is unseen data and hence cannot be used for the deep learning algorithm. A design choice was taken for not using the classifier training data for training the deep learning model, as including them only marginally improved the accuracy but largely increased the training time. Thus, only the untriaged bugs (explained in the data extraction subsection) is used for training the deep learning model. Also, using a nonoverlapping dataset for training the feature model and training the classifier model highlights the generalization ability of the features. 

## **4.4 Training Data for Classification** 

For training and testing the supervised classifier, a 10-fold cross validation model as proposed by Betternburg et al [4] is followed. All the fixed bug reports are arranged in chronological order and split into 11 sets. Starting from the second fold, every fold is used as a test set, with the cumulation of previous folds for training. 

> 6http://www.nltk.org/api/nltk.tokenize.html 

