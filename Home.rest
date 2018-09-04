+ Данные (загрузка-выгрузка, фолды)
https://opendatascience.slack.com/archives/CBU0W7318/p1532082842000286
Женя недоработал. Сделал фолды стратифицированные по глубине
https://www.kaggle.com/drn01z3/create-k-fold-splits-depths-stratified

arsenyinfo [12:52 AM]
алсо есть 500 (в трейне и тесте в сумме, разбивку не смотрел) абсолютно черных картинок

bloodaxe [Jul 28th at 4:02 PM]
Наверняка в прошлых задачах уже было восстановление мозаики. Есть у кого-то реализация чтоб с нуля не писать
bonlime [20 days ago]
https://www.kaggle.com/bonlime/train-test-image-mosaic
немного попиарю свой же код

https://opendatascience.slack.com/archives/CBU0W7318/p1532949979000019
mrlzla [Jul 30th at 2:26 PM]
Кто-нибудь уже использовал как-нибудь глубину?)

bloodaxe [7:29 PM]
Народ начал лики находить https://www.kaggle.com/themixedfermions/mask-hotmaps

https://www.kaggle.com/c/tgs-salt-identification-challenge/discussion/62199
I think we will go with a 5-fold CV stratified on depth as implemented here.
https://github.com/neptune-ml/open-solution-salt-detection/blob/master/src/utils.py

https://www.kaggle.com/c/tgs-salt-identification-challenge/discussion/61805
Quick run-length converter?

+ Аугментации
https://opendatascience.slack.com/archives/CBU0W7318/p1532505606000525
Lasteg [Jul 25th at 11:00 AM]
Поможете нубу? 
Решил пощупать нейроночки, взял вот этот кернелл https://www.kaggle.com/nikhilroxtomar/u-net-dropout-augmentation-stratification/ и запускаю его на своей машине локально.
Загрузка CPU 28% GPU 44%, как я понимаю, это не норма и надо, чтобы GPU было 100% 
Что делать? В какую сторону копать?

ternaus [24 days ago]
А зачем ресемплить? Pad + crop
 
ternaus [24 days ago]
https://albumentations.readthedocs.io/en/latest/_modules/albumentations/augmentations/transforms.html#PadIfNeeded
https://albumentations.readthedocs.io/en/latest/_modules/albumentations/augmentations/transforms.html#CenterCrop

https://opendatascience.slack.com/archives/CBU0W7318/p1534768861000100
привет, а какие кто аугментации использует, кроме того чтоб поворачивать, val_acc локально стабильно до 0.94, а на LB 0.78

+ Лосс
https://opendatascience.slack.com/archives/CBU0W7318/p1532263814000043
arsenyinfo [Jul 22nd at 3:50 PM]
с каким лоссом модно учить бейзлайн? на ванильном iou сильно оверпредиктит
Я учу bce + jaccard. На очереди лаваш лосс
что такое лаваш лосс?
https://arxiv.org/abs/1705.08790
https://github.com/bermanmaxim/LovaszSoftmax

BCE (binary_cross_entropy ) is perfectly fine for this task as target loss. At least with BCE it's a no-problem to get 0.8+ on LB. However, if your score is way less, a more sophisticated loss wouldn't do any help due to weakness of the model itself. Keep going!

Metric Explanation
https://www.kaggle.com/c/tgs-salt-identification-challenge/discussion/62717
@Tim Joseph : I am using the metric used by neptune.ml team
I created a simplified code for calculating the metric based on your explanation. Just one line of code to calculate the metric after you calculate the IOU. No need to loop thru each threshold. classification_precision = ((iou-0.451)*2*10).floor()/10 https://www.kaggle.com/kswamy15/metric-calc-simplified-code?scriptVersionId=5229255
https://github.com/neptune-ml/open-solution-salt-detection/blob/master/src/metrics.py

+ Approaches
selim_sef [Aug 1st at 4:36 PM]
кто-то еще  пользуется ванильным юнетом :scream:
Leigh.plt [29 days ago]
http://blog.kaggle.com/2017/12/22/carvana-image-masking-first-place-interview/ Зимние посиделки с Unet
kohrah [29 days ago]
Или вот: https://opendatascience.slack.com/archives/C8TUAT38B/p1526148599000010

sorokinv [10:06 PM]
Народ начал рассказывать о годичной давности плюшках под новым соусом: dice, log-dice, dice+bce и тд : https://www.kaggle.com/alexanderliao/u-net-bn-aug-strat-dice/notebook

https://arxiv.org/abs/1801.05746 TernausNet: U-Net with VGG11 Encoder Pre-Trained on ImageNet for Image Segmentation
https://github.com/ternaus/TernausNetV2 
http://blog.kaggle.com/2017/12/22/carvana-image-masking-first-place-interview/

do you use keras to build you models? if so, may I know how you implement pre-trained models as encoder into an unet? I saw people do these with pytorch, but i am not familiar with it.
Hi MengYe, you may use this as reference implementation: https://github.com/killthekitten/kaggle-carvana-2017/blob/master/models.py

amaia [7:06 PM]
Deep semi-supervised learning
https://www.kaggle.com/c/tgs-salt-identification-challenge/discussion/63715#372905 :hengcherkeng:

+ Baselines
dremovd [1:08 AM]
https://www.kaggle.com/dremovd/goto-pytorch-baseline            (tourch)
0.684
Я залил свой бейзлайн на pytorch который я собрал для участников GoTo
Это мой первый кернел на pytorch. Он примерно на 80-90% состоит из чужого кода (в частности модель взята из примера @ternaus). Просьба не пинать за плохой код и ставить “upvote” если кернел пригодился.
Leigh.plt [1 month ago]
Там версия старая и для адекватной работы оборачивать в Variable приходиться. Муторное дело ( 
В новой версии 0,4,1 добавлена возможность Subset из больших по размеру сетов семплить (удобно) (edited)
Leigh.plt [1 month ago]
Подправил для v0.3
https://www.kaggle.com/leighplt/goto-pytorch-fix-for-v0-3
IlyaLion [6:59 PM]
Пытаюсь обучить Unet11 отсюда: https://www.kaggle.com/leighplt/goto-pytorch-fix-for-v0-3
До этого обучал другие :unet: и всё было хорошо, всё сходилось. А тут вообще всё плохо, около 0.4, даже близко не похоже на мои предыдущие результаты, хотя в кернеле у автора доходит до 0.177. В чём может быть проблема? Пробовал и pretrained, та же фигня
Перевожу картинку в RGB, затем увеличиваю до 128x128 (edited)
Leigh.plt - ник автора кернела в ODS
nizhib [10 days ago]
`model(Variable(image))`
Если питорч 0.4.1, то и код под него переводи -- `with torch.no_grad()` или `torch.set_grad_enabled(is_training)`, так сможешь вернуть батч побольше


https://www.kaggle.com/c/tgs-salt-identification-challenge/discussion/61798
We have an implementation that uses Renset encoders in this repo. Feel free to use it however you like.
https://github.com/neptune-ml/open-solution-salt-detection   (tourch)
Btw I am training unet with renset152 backbone right now here.
https://app.neptune.ml/-/dashboard/group/72b096f5-c83b-4be3-a41b-dad7c0049574


U-net with simple ResNet Blocks
https://www.kaggle.com/shaojiaxin/u-net-with-simple-resnet-blocks   (keras)
31 (0.789)

U-Net-BN-Aug-Strat-Lovasz_Softmax/DICE
https://www.kaggle.com/alexanderliao/u-net-bn-aug-strat-lovasz-softmax-dice  (keras)
49 (0.772)

U-net, batchnorm, augmentation, stratification
https://www.kaggle.com/dingdiego/u-net-batchnorm-augmentation-stratification   (keras)
34 (0.76)
Leigh.plt [11:39 PM]
Ванильный автоконфиг всетки рулит ) Народ подхватил:
https://www.kaggle.com/dingdiego/u-net-batchnorm-augmentation-stratification

UNet with depth
https://www.kaggle.com/bguberfain/unet-with-depth    (TF)
101 (0.71)

U-net, dropout, augmentation, stratification
https://www.kaggle.com/phoenigs/u-net-dropout-augmentation-stratification    (keras)
207 (0.71)

Intro to seismic, salt, and how to geophysics
https://www.kaggle.com/jesperdramsch/intro-to-seismic-salt-and-how-to-geophysics  (keras)
451 (0.62)

--------------------
https://www.kaggle.com/meaninglesslives/apply-crf-unet-resnet
24 (0.794)

https://www.kaggle.com/lpachuong/apply-crf-unet-bn-diceloss
23 (0.79)

https://www.kaggle.com/meaninglesslives/apply-crf
82 (0.744)

https://www.kaggle.com/zahedi/rle-masks-blend
11 (0.785)

https://www.kaggle.com/divrikwicky/u-net-with-simple-resnet-blocks-forked
(0.797)
https://www.kaggle.com/nikhilroxtomar/u-net-with-simple-resnet-blocks  (keras)
4 (0.791)
https://www.kaggle.com/shaojiaxin/u-net-with-simple-resnet-blocks  (keras)
31 (0.789)

https://www.kaggle.com/dingli/seismic-data-analysis-with-u-net  (keras)
31 (0.776)

https://www.kaggle.com/ashishpatel26/u-net-bn-aug-strat-dice  (keras)
7 (0.767)