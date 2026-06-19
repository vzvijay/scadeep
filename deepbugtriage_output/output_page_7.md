DeepTriage: Exploring the Effectiveness of Deep Learning for Bug Triaging 

Website: http://bugtriage.mybluemix.net/, 

|**Threshold**|**Classifer**|**CV#1**|**CV#2**|**CV#3**|**CV#4**|**CV#5**|**CV#6**|**CV#7**|**CV#8**|**CV#9**|**CV#10**|**Average**|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Min. train<br>samples<br>per class =<br>0|BOW + MNB|21.9|25.0|26.0|23.0|23.7|25.9|26.3|26.1|28.7|33.3|26.0±3.0|
||BOW + Cosine|18.4|20.1|21.3|17.8|20.0|20.6|20.4|20.9|21.1|21.5|20.2±1.2|
||BOW + SVM|11.2|09.3|09.5|09.5|09.4|10.1|10.4|09.9|10.5|10.8|10.1±0.6|
||BOW + Softmax|12.5|08.5|08.6|08.7|08.6|08.5|09.1|08.9|08.7|08.7|09.1±1.1|
||DBRNN-A + Softmax|34.9|36.0|39.6|35.1|36.2|39.5|39.2|39.1|39.4|39.7|**37.9**±**1.9**|
|Min. train<br>samples<br>per class =<br>5|BOW + MNB|22.2|25.2|26.1|23.1|23.8|26.0|26.5|26.3|29.2|33.6|26.2±3.1|
||BOW + Cosine|18.6|20.2|21.4|18.2|19.1|20.7|21.1|21.0|21.6|22.0|20.4±1.3|
||BOW + SVM|11.3|11.1|08.1|08.3|09.2|09.0|08.9|08.7|08.5|09.0|09.2±1.0|
||BOW + Softmax|12.8|11.1|11.1|09.3|11.1|09.8|10.4|10.5|10.9|11.4|10.8±0.9|
||DBRNN-A + Softmax|32.2|33.2|37.0|36.4|37.1|37.2|38.3|39.0|39.1|38.2|**36.8**±**2.2**|
|Min. train<br>samples<br>per class =<br>10|BOW + MNB|22.4|25.5|26.4|23.3|24.1|26.5|26.8|27.0|30.1|34.3|26.6±3.3|
||BOW + Cosine|18.8|20.5|21.7|18.5|19.6|21.2|21.4|21.1|21.8|21.0|20.6±1.3|
||BOW + SVM|12.2|11.4|11.8|11.6|11.5|11.3|11.8|11.0|12.1|11.9|11.7±0.4|
||BOW + Softmax|11.9|11.3|11.2|11.2|11.3|11.1|11.4|11.3|11.2|11.5|11.3±0.2|
||DBRNN-A + Softmax|36.2|37.1|40.45|42.2|41.2|41.3|44.0|44.3|45.3|46.0|**41.8**±**3.1**|
|Min. train<br>samples<br>per class =<br>20|BOW + MNB|22.9|26.2|27.2|24.2|24.6|27.6|28.2|28.9|31.8|36.0|27.8±3.7|
||BOW + Cosine|19.3|20.9|22.2|19.4|20.0|22.3|22.3|22.9|23.1|23.0|21.5±1.4|
||BOW + SVM|12.2|12.0|11.9|11.9|11.6|11.5|11.3|11.6|11.6|11.9|11.7±0.3|
||BOW + Softmax|11.9|11.8|11.4|11.3|11.2|11.1|11.0|11.8|11.3|11.7|11.5±0.3|
||DBRNN-A + Softmax|36.7|37.4|41.1|42.5|41.8|42.6|44.7|46.8|46.5|47.0|**42.7**±**3.5**|



**Table 2: Rank-** 10 **accuracy obtained on the Google Chromium project across the ten cross validations. The average accuracy over the cross validation and standard deviation is also reported. The best performing results are shown in bold.** 

|**Threshold**|**Classifer**|**CV#1**|**CV#2**|**CV#3**|**CV#4**|**CV#5**|**CV#6**|**CV#7**|**CV#8**|**CV#9**|**CV#10**|**Average**|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Min. train<br>samples<br>per class =<br>0|BOW + MNB|21.6|23.6|29.7|30.3|31.0|31.2|31.9|31.7|32.3|32.1|29.5±3.6|
||BOW + Cosine|16.3|17.4|19.5|21.3|22.5|23.2|24.0|25.5|27.5|29.1|22.6±3.9|
||BOW + SVM|13.6|14.6|14.9|14.0|12.1|12.9|11.7|13.7|14.4|14.1|13.6±1.0|
||BOW + Softmax|14.3|11.8|9.5|10.0|9.2|10.4|10.5|10.6|11.0|10.8|10.8±1.4|
||DBRNN-A + Softmax|30.1|31.7|35.2|33.0|34.1|35.9|34.8|34.2|34.6|35.1|**33.9**±**1.7**|
|Min. train<br>samples<br>per class =<br>5|BOW + MNB|20.7|23.8|29.7|31.4|31.7|33.8|35.6|36.7|35.8|36.2|31.5±5.2|
||BOW + Cosine|15.7|17.7|19.9|21.4|22.8|24.7|26.4|27.5|29.4|29.9|23.5±4.6|
||BOW + SVM|16.4|12.9|11.5|10.4|13.4|13.8|12.7|12.0|12.8|13.1|12.9±1.5|
||BOW + Softmax|14.9|13.5|12.5|10.6|11.4|12.8|12.1|13.3|12.4|14.0|12.7±1.2|
||DBRNN-A + Softmax|33.8|31.5|35.8|35.3|34.7|36.8|37.1|38.4|37.7|38.0|**35.9**±**2.1**|
|Min. train<br>samples<br>per class =<br>10|BOW + MNB|18.4|23.9|29.8|33.4|36.7|39.4|38.5|40.8|41.3|42.5|34.5±7.7|
||BOW + Cosine|16.0|18.0|20.0|21.4|22.7|25.7|27.8|30.4|33.1|35.5|25.1±6.2|
||BOW + SVM|17.5|15.6|16.5|16.4|16.4|17.0|17.2|17.4|16.9|16.2|16.7±0.6|
||BOW + Softmax|15.6|14.2|14.4|13.9|14.0|13.4|13.8|14.5|14.9|14.1|14.3±0.6|
||DBRNN-A + Softmax|32.5|33.7|35.5|36.5|36.4|34.4|36.1|37.3|38.9|39.6|**36.1**±**2.1**|
|Min. train<br>samples<br>per class =<br>20|BOW + MNB|21.3|24.3|30.2|34.8|38.5|39.4|37.5|40.7|42.1|41.8|35.1±7.0|
||BOW + Cosine|16.8|18.4|20.4|23.3|28.6|31.3|35.7|38.6|37.3|38.9|28.9±8.2|
||BOW + SVM|14.6|15.2|16.4|14.5|13.9|15.7|16.8|15.6|16.1|16.4|15.5±0.9|
||BOW + Softmax|18.8|16.4|11.4|10.5|11.8|13.1|13.6|14.3|14.8|15.3|14.0±2.4|
||DBRNN-A + Softmax|33.3|34.9|36.5|36.8|37.7|39.0|41.3|42.6|41.1|43.3|**38.8**±**3.2**|



**Table 3: Rank-** 10 **accuracy obtained on the Mozilla Core project across the ten cross validations. The average accuracy over the cross validation and standard deviation is also reported. The best performing results are shown in bold.** 

## **5.3 Result Analysis** 

The results obtained in the Google Chromium, Mozilla Core, and Mozilla Firefox datasets are shown in Table 2, Table 3, and Table 4, 

respectively. The main research questions focused in this paper are answered using the obtained results. 

**RQ1: Is it feasible to automated perform bug triaging using deep learning?** 

