import torch
import torch.nn as nn
from GoogLeNet_V1 import googlenet
from torchsummary import summary
from GoogLeNet_V5_Xception import xception

device = torch.device('cuda' if torch.cuda.is_available else 'cpu')
model = googlenet(120).to(device)
#model = xception(120).to(device)
print(model)
summary(model,input_size=(3,224,224))



#Xception参数
"""
================================================================
Total params: 21,038,584
Trainable params: 21,038,584
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 956.28
Params size (MB): 80.26
Estimated Total Size (MB): 1037.11
----------------------------------------------------------------

"""
#V1参数
"""
================================================================
Total params: 6,096,552
Trainable params: 6,096,552
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 94.10
Params size (MB): 23.26
Estimated Total Size (MB): 117.93
----------------------------------------------------------------

"""
