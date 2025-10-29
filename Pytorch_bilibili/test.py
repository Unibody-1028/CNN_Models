# time: 2023/10/4 14:48
# creater:guopengpeng
import torch


#RELU
a = torch.tensor([[0.1,0.2,0.3],
                  [-0.1,-0.2,-0.3]])
b = torch.zeros_like(a)
print(torch.where(a>0,a,b))




