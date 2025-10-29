# time: 2023/10/4 9:47
# creater:guopengpeng
import torch

#torch.chunk 分割tensor
a = torch.rand([3,2])
b,c = torch.chunk(a,chunks=2,dim=0)
print(b)
print(c)

#hstack dstack分别沿axis0和axis1堆叠



#torch.gather(不常用，不懂)
a = torch.arange(3,12).view(3,3)
print(a)
index = torch.tensor([[2,1,0]])
b = a.gather(0,index)
print(b)
print("---------------------")
b = a.gather(1,index)
print(b)

#torch.reshape改变tensor形状,不改变元素顺序和值
a = torch.rand([4,2])
print("Before reshape:{}".format(a))
b = torch.reshape(a,(2,4))
print("After reshape:{}".format(b))


#torch.zeros(3,5).scatter_(0,index,src)(不懂)

#scatter  scatter_add


#torch.split 默认的dim=0，即竖直方向划分
a = torch.arange(10).reshape(5,2)
print(a)
print("--------------------------------------")
print(torch.split(a,2))
print("--------------------------------------")
print(torch.split(a,[1,4]))

#torch.squeeze() 对多余的维度进行压缩

b = torch.rand([3,2])
c = torch.reshape(b,[3,1,2])
print(c)
d = torch.squeeze(c)
print(d)


#torch.stack堆叠产生一个新的维度
a = torch.rand([4,2])
b = torch.rand([4,2])
c = torch.stack((a,b))
print(c.shape)







