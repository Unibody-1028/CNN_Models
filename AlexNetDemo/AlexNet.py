# time: 2023/10/4 23:38
# creater:guopengpeng

'''
当输入一张图片时,AlexNet模型会经过以下步骤进行处理;

输入图片的数据会传递给模型的前向传播函数forward。
( forward()函数是通过继承自torch.nn.Module的AlexNet类中的__call__()方法来调用的。
在 torch.nn.Module 类中,__call__() 方法被调用时,会自动调用类定义中的 forward() 方法。
因此,当我们使用模型对象(net)调用时,会自动触发 forward() 方法的执行。)

在前向传播函数中,输入图片首先会通过特征提取部分self.features。
(该部分由一系列卷积层、ReLU激活函数和最大池化层组成,用于提取图片中的关键特征。
这些操作有助于捕捉图像中的局部模式和结构信息。)

经过特征提取部分后,得到的特征图将被展平为一维向量,以便输入到全连接层。

接下来,展平的特征向量会经过分类器部分self.classifier。
该部分由全连接层和ReLU激活函数组成,用于将提取到的特征映射到类别空间并进行分类预测。

最后输出的结果是一个包含各个类别预测概率的向量。
可以使用softmax函数将这些概率归一化,得到最终的分类结果。



搭建AlexNet网络需要编写以下内容;

构造函数(__init__);在构造函数中定义网络的结构、层的参数等。
这里需要定义特征提取部分和分类器部分的层序列,并可以选择是否对权重进行初始化。

前向传播函数(forward);
在前向传播函数中定义前向计算的流程。
输入数据经过特征提取部分和分类器部分的处理流程,得到最终的预测结果。

权重初始化函数(_initialize_weights,可选);
可以编写该函数来初始化模型的权重。
根据每种层类型,选择合适的初始化策略,并将初始化后的权重赋值给对应的层。

在搭建网络时,需要注意以下问题;

网络结构设计;
根据任务需求和数据特点,选择适合的网络结构。
在AlexNet中,特征提取部分采用了卷积层和池化层的叠加,分类器部分采用了全连接层。
根据实际情况,可以增加或减少层的数量、调整层的参数等。

参数配置;根据具体任务,设置合适的超参数,如学习率、损失函数等。
数据预处理;在输入图片之前,通常需要对图片进行预处理操作,例如缩放到固定大小、归一化等,
以便更好地适应网络模型。

训练和优化;在搭建完网络后,需要定义训练循环并使用合适的优化器对网络进行训练,
以便使其学习任务特定的特征和进行准确的分类预测。

'''



import torch.nn as nn
import torch
from torchsummary import summary



#求梯度是为了什么呢？就是为了更新模型的参数(权重 W 和偏置 b)。
#所有参数值随机初始化(论文乱写一通),前向传播(提交论文),
# 误差函数(审稿),反向传播(审稿人;你这不行,改！),
# 参数更新(修改论文),前向传播,…；反反复复,论文发表(模型训练完毕)。
class AlexNet(nn.Module):
    def __init__(self, num_classes, init_weight=False):      #init_weight=False使用默认的初始化权重方法
        super(AlexNet, self).__init__()
        #特征提取器
        self.features = nn.Sequential(
            nn.Conv2d(3,96,kernel_size=11,stride=4,padding=2), #[3,224,224]-->[96,55,55]
            nn.ReLU(inplace=True),                             #贯序结构引入inplace=True对后续结果没有影响,但可能会造成梯度消失
            nn.MaxPool2d(kernel_size=3,stride=2),              #[96,55,55]-->[96,27,27]

            nn.Conv2d(96,256,kernel_size=5,padding=2),         #[96,27,27]-->[256,27,27]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3,stride=2),              #[256,27,27]-->[256,13,13]

            nn.Conv2d(256,384,kernel_size=3,padding=1),        #[256,13,13]-->[384,13,13]
            nn.ReLU(inplace=True),
            
            nn.Conv2d(384,384,kernel_size=3,padding=1),        #[384,13,13]-->[384,13,13]
            nn.ReLU(inplace=True),

            nn.Conv2d(384,256,kernel_size=3,padding=1),        #[384,13,13]-->[256,13,13]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3,stride=2)               #[256,13,13]-->[256,6,6]
        )
        #分类器
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),                                   #节点随机失活
            nn.Linear(256*6*6,4096),                             
            nn.ReLU(inplace=True),

            nn.Dropout(p=0.5),
            nn.Linear(4096,4096),
            nn.ReLU(inplace=True),
                
            nn.Linear(4096,num_classes)
        )

    #前向传播函数
    def forward(self,x):
        x = self.features(x)
        x = torch.flatten(x,start_dim=1) 
        #使用 torch.flatten 函数将 x 展平为一维张量。
        '''
        start_dim=1:表示从第1维度开始展平
        对于图片信息,第一维度是批次,第二维度是某张图片处理后的feature_map 的数量,
        然后第三第四维度是feature_map的高宽,对于同一张图片的feature_map来说
        也就是将feature_map打平成一维的向量
        '''
        #将特征提取后的二维数据变成一维,以便输入到分类器（全连接层）中进行分类任务。
        x = self.classifier(x)
        return x


def alexnet(num_classes):
    model = AlexNet(num_classes=num_classes)
    return model



# print(AlexNet(5))






