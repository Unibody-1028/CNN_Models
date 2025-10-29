import torch 
import torch.nn as nn
from VGGNet import vgg19
from torchsummary import summary



device = torch.device('cuda' if torch.cuda.is_available else 'cpu')
model = vgg19(120).to(device)


summary(model,input_size=(3,224,224))