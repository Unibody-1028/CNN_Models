from Resnet import resnet34
from Resnet import resnet50
from Resnet import resnet101
import torch
from torchsummary import summary
device = torch.device('cuda' if torch.cuda.is_available else 'cpu')

model = resnet101(100).to(device)
summary(model,input_size=(3,224,224))

# Total params: 21,335,972
# Trainable params: 21,335,972
# Non-trainable params: 0
# ----------------------------------------------------------------
# Input size (MB): 0.57
# Forward/backward pass size (MB): 96.28
# Params size (MB): 81.39
# Estimated Total Size (MB): 178.25