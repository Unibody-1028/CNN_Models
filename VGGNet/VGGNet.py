import torch
import torch.nn as nn

#out_size = (*input_size - fliter_size + 2*padding)/stride + 1
class VGG(nn.Module):
    def __init__(self,features,num_classes,init_weigths=False):
        super(VGG,self).__init__()
        self.features =features
        self.classfier = nn.Sequential(
            nn.Linear(512*7*7,4096),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(4096,4096),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(4096,num_classes)
        )

        if init_weigths:
            self._init_weights()

    def _init_weigths(self):
        for m in self.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.xavier_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias,0) 
            elif isinstance(m,nn.Linear):
                nn.init.normal_(m.weight,0,0.01)
                nn.init.constant_(m.bias,0)
    def forward(self,x):
        # N x 3 x 224 x 224 
        x = self.features(x)
        # N x 512 x 7 x 7
        x = torch.flatten(x,start_dim=1)
        # N x 512*7*7
        x = self.classfier(x)
        return x

def make_features(cfg:list):#接受的参数为list，网络结构存储在cfgs字典的值中(list形式)
    layers = []
    in_channels = 3
    for v in cfg:
        if v == "M":
            layers += [nn.MaxPool2d(kernel_size=2,stride=2)] # 将两个list连接起来
        else :
            conv2d = nn.Conv2d(in_channels,v,kernel_size=3,padding=1)
            layers+= [conv2d,nn.ReLU(True)]
            in_channels = v
    
    return nn.Sequential(*layers) #将layers解包并作为参数传递


cfgs = {
    'vgg11':[64,'M',128,'M',256,256,'M',512,512,'M',512,512,'M'],
    'vgg13':[64,64,'M',128,128,'M',256,256,'M',512,512,'M',512,512,'M'],
    'vgg16':[64,64,'M',128,128,'M',256,256,256,'M',512,512,512,'M',512,512,512,'M'],
    'vgg19':[64,64,'M',128,128,'M',256,256,256,256,'M',512,512,512,512,'M',512,512,512,512,'M'],
    
}


def vgg11(num_classes):
    cfg = cfgs['vgg11']
    model = VGG(make_features(cfg),num_classes=num_classes)
    return model

def vgg13(num_classes):
    cfg = cfgs['vgg13']
    model = VGG(make_features(cfg),num_classes=num_classes)
    return model

def vgg16(num_classes):
    cfg = cfgs['vgg16']
    model = VGG(make_features(cfg),num_classes=num_classes)
    return model

def vgg19(num_classes):
    cfg = cfgs['vgg19']
    model = VGG(make_features(cfg),num_classes=num_classes)
    return model






