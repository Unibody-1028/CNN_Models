# time: 2023/10/4 13:37
# creater:guopengpeng


import torch

#torch.take 将输入tensor看作一维tensor
a = torch.tensor([[4,2,7],
                  [6,2,1]])
b = torch.take(a,torch.tensor([0,1,2]))
print(b)


#torch.tile 沿行或列复制，或者同时复制
x = torch.tensor([1,2,3])
print(x.tile(2))
print("--------------")
y = torch.tensor([[1,2],
                  [3,4]])
print(torch.tile(y,(2,2)))
print(torch.tile(y,(2,1)))


print("------------------")


#torch.transpose dim0和dim1就是进行交换的维度
a = torch.rand([2,3])
print("Before Transpose:{}".format(a))
b = torch.transpose(a,0,1)
print("After Transpose:{}".format(b))


#torch.unbind
a = torch.rand([4,3])
print(a)
b = torch.unbind(a,dim=0)
print(b)
c = torch.unbind(a,dim=1)
print(c)



#torch.unsqueeze在指定维度增加一个维度


#torch.where

x = torch.randn(3,2)# randn 正态分布随机取样
y = torch.ones(3,2)
print(torch.where(x>0,x,y)) #如果x>0,则保留x，否则用y中的元素替换


#torch.manual_seed设置随机种子,CPU和GPU都生效
#torch.manual_seed(0)





#torch.bernoulli   伯努利分布，返回值为0或者1

a = torch.rand([3,3])
print(a)
print("--------------")
print(torch.bernoulli(a))


#torch.normal() 正态分布（高斯分布）
print(torch.normal(0,10,[2,2]))


#rand 从0-1区间内产生均匀分布，取不到1
#randint 从low到high随机取值，默认low=0
#randn 服从均值为零，标准差为1的正态分布，只需传入size


#torch.randperm(4)得到0，1，2，3四个元素的随机组合,可以用来生成随机索引




