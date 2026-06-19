Senthil Mani et al. 

Website: http://bugtriage.mybluemix.net/, 

|**Threshold**|**Classifer**|**CV#1**|**CV#2**|**CV#3**|**CV#4**|**CV#5**|**CV#6**|**CV#7**|**CV#8**|**CV#9**|**CV#10**|**Average**|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Min. train<br>samples<br>per class =<br>0|BOW + MNB|19.1|21.3|24.5|22.9|25.8|28.1|30.3|31.9|33.94|35.55|27.4±5.2|
||BOW + Cosine|17.3|20.3|22.9|25.4|26.9|28.3|29.8|27.5|28.9|30.1|25.7±4.1|
||BOW + SVM|13.4|11.4|13.8|15.5|14.5|14.5|14.3|14.4|14.6|14.6|14.1±1.0|
||BOW + Softmax|11.9|17.8|17.8|15.7|13.6|15.5|13.7|13.1|13.1|13.6|14.6±1.9|
||DBRNN-A + Softmax|33.6|34.2|34.7|36.1|38.0|37.3|38.9|36.3|37.4|38.1|**36.5**±**1.7**|
|Min. train<br>samples<br>per class =<br>5|BOW + MNB|21.1|26.8|31.1|33.4|36.5|36.0|37.6|36.9|34.9|36.5|33.1±5.1|
||BOW + Cosine|20.8|23.0|23.7|26.2|27.4|29.2|32.3|32.7|34.1|35.2|28.5±4.8|
||BOW + SVM|14.4|16.0|17.8|17.8|17.8|16.3|16.7|16.7|16.7|15.2|16.5±1.1|
||BOW + Softmax|18.2|14.8|16.7|16.7|15.4|14.5|12.5|12.9|12.9|13.7|14.8±1.8|
||DBRNN-A + Softmax|27.6|34.9|37.9|38.7|40.1|42.3|45.2|44.9|45.0|44.5|**40.1**±**5.3**|
|Min. train<br>samples<br>per class =<br>10|BOW + MNB|21.7|27.6|32.1|34.8|37.7|34.6|32.6|34.7|36.7|38.5|33.1±4.8|
||BOW + Cosine|18.1|21.2|24.4|27.0|28.3|30.1|32.3|34.00|35.4|36.6|28.7±5.8|
||BOW + SVM|09.9|09.9|11.8|11.8|11.8|12.8|12.9|12.9|12.9|12.8|11.9±1.1|
||BOW + Softmax|14.3|15.6|12.1|09.5|09.5|11.2|12.0|12.6|12.1|12.7|12.1±1.8|
||DBRNN-A + Softmax|35.1|36.4|40.5|42.5|45.4|47.4|48.9|49.1|51.1|51.4|**44.8**±**5.6**|
|Min. train<br>samples<br>per class =<br>20|BOW + MNB|22.0|22.8|23.6|26.3|29.2|32.3|34.4|36.4|38.6|38.4|30.4±6.2|
||BOW + Cosine|18.4|21.9|25.1|27.5|29.1|31.4|33.8|35.9|36.7|38.3|29.8±6.3|
||BOW + SVM|18.7|16.9|15.4|18.2|20.6|19.1|20.3|21.8|22.7|21.9|19.6±2.2|
||BOW + Softmax|16.5|13.3|13.2|13.8|11.6|12.1|12.3|12.3|12.5|12.9|13.1±1.3|
||DBRNN-A + Softmax|38.9|37.4|39.5|43.9|45.0|47.1|50.5|53.3|54.3|55.8|**46.6**±**6.4**|



**Table 4: Rank-** 10 **accuracy obtained on the Mozilla Firefox project across the ten cross validations. The average accuracy over the cross validation and standard deviation is also reported. The best performing results are shown in bold.** 

**==> picture [232 x 169] intentionally omitted <==**

**Figure 8: The rank-** 10 **average accuracy of the deep learning algorithm on all three datasets by using only title or title along with the description in bug report. Discarding the description reduces the performance significantly, addressing RQ4.** 

From the obtained results, it can be clearly observed that the deep learning the representation of a bug report is a feasible and potentially competent approach for bug triaging. The proposed DBRNNA approach provided rank-10 triaging accuracy in the range of 34 − 47%. All the experiments are executed in an Intel(R) Xeon(R) CPU E5-2660 v3, running at 2.60GHz and with a Tesla K80 GPU. 

Learning the feature representation model and training the classifier are usually offline tasks and do not contribute towards the testing time. For example in the Google Chroimum dataset, training the DBRNN-A takes about 300 seconds per epoch. For the entire CV#10 subset, training and testing time the softmax classifier takes about 121 seconds and 73 seconds, respectively. However, after training the models, developer assignment for a new bug report takes only 8 milliseconds using the proposed approach (feature extraction + classification), highlighting the speed of the proposed approach. 

**RQ2: How does the unsupervised feature engineering approach perform, compared to traditional feature engineering approaches?** It can be concretely observed from the results that the feature learning using DBRNN-A outperforms the traditional BOW feature model. In Chromium dataset, rank-10 average accuracy of BOW + Softmax is around 9 − 12%, while the best performing classifier provides 26 − 28%. This shows the challenging nature of the bug triaging problem in the large dataset that we have created. However, DBRNN-A provides a rank-10 average accuracy in the range of 37 − 43% improving results by 12 − 15%. Similarly in Mozilla Core, we observe a 3−5% improvement and in Mozilla Firefox, we observe a 7 − 17% improvement in rank-10 average accuracy by using deep learning features because the deep learning model could memorize the context from longer sentences in a bug report reasoning for the large improvement in performance. From the results, we observe that for BOW features MNB and cosine distance based matching outperforms SVM and softmax classifier. Although SVM is a popular choice of a supervised classifier, for real numbered sparse features in BOW model, feature independence which is assumed both in MNB and cosine distance matching proves successful. 

