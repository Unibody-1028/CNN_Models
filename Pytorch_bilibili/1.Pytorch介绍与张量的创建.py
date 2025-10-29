# time: 2023/9/23 10:55
# creater:guopengpeng

#tensors：多维数组，对模型的输入输出进行编码
#tensor可以在硬件加速器上运行，例如GPU。支持自动微分

import numpy as np
import torch


#判断可用设备，如果cuda可用，则使用GPU，否则使用CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("using {} device.".format(device))

#创建一个tensor
# 1.从列表中创建一个张量
a = [[1,2],[3,4]]
print(type(a))
b = torch.tensor(a)
print(type(b))
print(b.dtype)

# 2.从numpy array中创建张量
a = np.random.normal((2,3))
print(torch.tensor(a))
print(type(torch.tensor(a)))

# 3.从another tensor创建张量
b = torch.tensor(a)
c = torch.ones_like(b)#c为全为一的tensor，维度和b相同,数据类型业和b相同
d = torch.zeros_like(b)#d为全为0的tensor，维度和b相同
e = torch.rand_like(b)#e是一个随机数构成的tensor，维度和b相同
print(type(c))
print(c)
print(type(d))
print(d)
print("e_type:{}".format(type(e)))
print(e)
print("-------------------------------------")



#生成一个2，2的随机、全一、全零tensor，参数可以是元组或者列表
#默认dtype为float32
a = torch.rand((2,2))
b = torch.ones((2,2))
c= torch.zeros((2,3))
print(a)
print(b)
print(c)
print("a,b,c的dtype分别为：{},{},{}".format(a.dtype,b.dtype,c.dtype))

print(a.shape)

if torch.cuda.is_available():#如果cuda可用，则将tensor a移动到GPU
    a = a.to("cuda")
print(a.device)

#tensor操作

a = torch.tensor(1)
print(torch.is_nonzero(a))#不是0张量则返回True

a = torch.rand((2,2))#返回a中的元素个数
print(torch.numel(a))

#设置默认的数据类型
# torch.set_default_tensor_type(torch.DoubleTensor)
# x = torch.zeros([5,5],dtype=torch.int32)
# print(x.dtype)
# y = torch.zeros([5,5])
# print(y.dtype)

#torch.arange只传入一个参数时，start默认为0，步长为1
# ,产生的tensor包含start不包含end，前闭后开
n = torch.arange(5)
print(n)
print("-----------------------")
m = torch.arange(0,5,2)
print(m)
print(m.dtype)
print("-----------------------")

#torch.range包含end而且数据类型为float32
n = torch.range(0,5)
print("range:{}".format(n))
print(n.dtype)


#torch.eye只传入参数m时产生一个对角线元素全为1的方阵tensor
a = torch.eye(3)
print(a)

#torch.full创建指定形状的tensor，填充值可以指定,torch.one*10同样可以实现
b = torch.full([5,5],10)
print(b)
print("---------------------------")
a = torch.ones([5,5],dtype=torch.int32)*10
print(a)

#torch.full_like创建一个形状和a相同的tensor，填充值可以指定torch.ones_like*3同样可以实现
b = torch.full_like(a,3)
print(b)


#torch.cat  tensor拼接,dim=0:竖向拼接，dim=1：横向拼接
a = torch.rand([2,2])
b = torch.rand([2,3])
c = torch.cat([a,b],dim=1)
print(c)



