Senthil Mani et al. 

Website: http://bugtriage.mybluemix.net/, 

|**Paper**|**Information used**|**Feature ex-**<br>**tracted**|**Approach**|**Dataset**|**Performance**|
|---|---|---|---|---|---|
|Bhattacharya et<br>al., 2010 [5]|title, description, keywords,<br>product, component, last de-<br>veloper activity|tf-idf + bag-<br>of-words|Naive<br>Bayes<br>+<br>Tossing graph|Eclipse# 306,297<br>Mozilla# 549,962|Rank#5 accuracy 77.43%<br>Rank#5 accuracy 77.87%|
|Tamrawi et al.,<br>2011[28]|title, description|terms|A fuzzy-set fea-<br>ture for each word|Eclipse# 69829|Rank#5 accuracy 68.00%|
|Anvik<br>et.<br>Al.,<br>2011 [2]|title, description|normalized tf|Naive Bayes, EM,<br>SVM, C4.5, near-<br>est neighbor, con-<br>junctive rules|Eclipse# 7,233<br>Firefox# 7,596|Rank#3 prec. 60%, recall<br>3%<br>Rank#3 prec. 51%, recall<br>24%|
|Xuan<br>et.<br>Al.,<br>2012 [33]|title, description|tf-idf, devel-<br>oper prioriti-<br>zation|Naive Bayes, SVM|Eclipse# 49,762<br>Mozilla# 30,609|Rank#5 accuracy 53.10%<br>Rank#5 accuracy56.98%|
|Shokripour et al.<br>2013 [27]|title, description, detailed<br>source code info|weighted un-<br>igram noun<br>terms|Bug location pre-<br>diction + devel-<br>oper expertise|JDT-Debug# 85<br>Firefox# 80|Rank#5 accuracy 89.41%<br>Rank#5 accuracy59.76%|
|Wang et al., 2014<br>[29]|title, description|tf|Active developer<br>cache|Eclipse# 17,937<br>Mozilla# 69,195|Rank#5 accuracy 84.45%<br>Rank#5 accuracy55.56%|
|Xuan et. al., 2015<br>[32]|title, description|tf|feature selection<br>with Naive Bayes|Eclipse# 50,000<br>Mozilla# 75,000|Rank#5 accuracy 60.40%<br>Rank#5 accuracy46.46%|
|Badashian et. al.,<br>2015 [3]|title, description, keyword,<br>project language, tags from<br>stackoverfow,github|Keywords<br>from bug and<br>tags|Social<br>expertise<br>with<br>matched<br>keywords|20 GitHub projects,<br>7144 bug reports|Rank#5 accuracy 89.43%|
|Jonsson et. al.,<br>2016 [14]|title, description|tf-idf|Stacked General-<br>ization of a classi-<br>fer ensemble|Industry# 35,266|Rank#1 accuracy 89%|



**Table 5: Summary of various machine learning based bug triaging approaches available in literature, explaining the features and approach used along with its experimental performance.** 

et. al. [3] identify developers’ expertise using stack overflow and keywords from bug description. 

From table 5, we observe that many different feature models such as tf, normalized tf, tf-idf, and n-grams have been employed. Choosing which feature model to use is an engineering design choice and it is challenging to choose which feature model will best represent the collected data. In this research, we address this challenge and design a deep bidirectional RNN which directly learns the best feature representation from the data in an unsupervised fashion. Further, we move beyond a word level representation model and propose a sequence of word representation model, to learn a unified representation for the entire bug report. 

Core (314,388), and Mozilla Firefox (162,307). Experimental results shows DBRNN-A along with softmax classifier outperforms the bag-of-words model, improving the rank-10 average accuracy in all three datasets. Further, it was studied that using only the title information for triaging significantly reduces the classification performance highlighting the importance of description. The transfer learning ability of the deep learning model is experimentally shown, where the model learnt on the Chromium dataset competitively triaged the bugs in the Mozilla dataset. Additionally, the dataset along with its complete benchmarking protocol and the implemented source code is made publicly available to increase the reproducibility of this research. 

## **9 CONCLUSION** 

In this research we proposed a novel software bug report (title + description) representation algorithm using deep bidirectional Recurrent Neural Network with attention (DBRNN-A). The proposed deep learning algorithm learns a paragraph level representation preserving the ordering of words over a longer context and also the semantic relationship. The performance of four different classifiers, multinomial naive Bayes, cosine distance, support vector machines, and softmax classifier are compared. To perform experimental analysis, bug reports from three popular open source bug repositories are collected - Google Chromium (383,104), Mozilla 

## **REFERENCES** 

- [1] John Anvik, Lyndon Hiew, and Gail C Murphy. Who should fix this bug? In _International Conference on Software Engineering_ , pages 361–370, 2006. 

- [2] John Anvik and Gail C Murphy. Reducing the effort of bug report triage: Recommenders for development-oriented decisions. _ACM Transactions on Software Engineering and Methodology_ , 20(3):10, 2011. 

- [3] Ali Sajedi Badashian, Abram Hindle, and Eleni Stroulia. Crowdsourced bug triaging. In _International Conference on Software Maintenance and Evolution_ , pages 506–510. IEEE, 2015. 

- [4] Nicolas Bettenburg, Rahul Premraj, Thomas Zimmermann, and Sunghun Kim. Duplicate bug reports considered harmful ... really? In _International conference on Software maintenance_ , pages 337–345. IEEE, 2008. 

- [5] Pamela Bhattacharya and Iulian Neamtiu. Fine-grained incremental learning and multi-feature tossing graphs to improve bug triaging. In _International Conference on Software Maintenance_ , pages 1–10, 2010. 

