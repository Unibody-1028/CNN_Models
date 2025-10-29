import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms,datasets
from tqdm import tqdm
from AlexNet import AlexNet

def main():
    # 判断可用设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    #判断数据集路径是否存在
    data_path = r"C:\Users\m\PycharmProjects\pythonProject\AlexNetDemo\flower"
    assert os.path.exists(data_path),"{} path does not exist.".format(data_path)

    #数据预处理
    '''
    ToTensor()能把灰度范围从0-255变换到0-1的Tensor

    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    第一个元组是均值,第二个元组是标准差,元组内有三个的原因是因为输入是三个维度RGB
    也就是变成一个均值为零,方差为1的正态分布,这样的数据输入格式可以是神经网络更快收敛


    transforms.Resize(224)是将图像的最短边缩放到指定的长度为224,同时保持原始图像的宽高比。
    这意味着,如果原始图像的宽度大于高度,那么调整后的图像的宽度将是224,而高度将根据宽高比进行相应的缩放。
    同样,如果原始图像的高度大于宽度,调整后的图像的高度将是224,而宽度将根据宽高比进行相应的缩放。
    transforms.Resize((224, 224))则精确地将图像调整为指定的尺寸(224, 224),
    无论原始图像的宽高比如何,都会进行拉伸或压缩使其匹配目标尺寸。
    '''
    data_transform = {
        "train" : transforms.Compose([transforms.Resize(224),
                                      transforms.CenterCrop(224),
                                      transforms.ToTensor(),
                                      transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))]),



        "val" : transforms.Compose([transforms.Resize((224,224)), 
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
    }

    #使用ImageFloder加载数据集中的图像,并使用先前定义的data_transforms操作来处理图像,
    # ImageFloder会返回图像路径和对应的标签(image path,class_index) tuples
    train_dataset = datasets.ImageFolder(root=os.path.join(data_path,"train"),transform=data_transform["train"])
    validate_dataset = datasets.ImageFolder(root=os.path.join(data_path,"val"),transform=data_transform["val"])
    train_num = len(train_dataset)
    val_num = len(validate_dataset)

    #使用class_to_index给类别一个index作为训练时的标签 {'daisy':0, 'dandelion':1, 'roses':2, 'sunflower':3, 'tulips':4}
    flower_list = train_dataset.class_to_idx
    #将原始的 flower_list 字典中的键值对进行翻转，即将原来的键作为新字典的值，原来的值作为新字典的键。
    flower_list = dict((val,key)for(key,val) in flower_list.items())

    #字典写成一个json文件
    json_str = json.dumps(flower_list,indent=4) #indent=4代表json文件中缩进四个字符
    with open(os.path.join(data_path,"class_indices.json"),'w') as json_file:
        json_file.write(json_str)
    
    batch_size = 64


    #使用 DataLoader 将 ImageFloder 加载的数据集处理成batch加载模式
    #pin_memory = True将加载的数据存储在 CUDA 固定内存中

    #num_workers 参数设置为 1 ,DataLoader 会创建一个额外的子进程来加载数据。
    # 这个子进程负责在后台加载数据,并将加载好的数据传递给主进程。
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               #num_workers = 1,
                                               pin_memory = True)
    validate_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=4,
                                                  shuffle = False
                                                  )
    print("Using {} images for training , {} images for validatetion".format(train_num,val_num))

    #模型实例化,送进cuda设备
    net = AlexNet(num_classes = 5)
    net.to(device)

    #指定损失函数；指定优化器；指定epoch和权重的存储地址
    loss_function = nn.CrossEntropyLoss() #交叉熵损失
    optimizer = optim.Adam(net.parameters(),lr=0.0002)
    epochs = 50
    
    #创建保存模型权重的文件夹路径,如果不存在则调用os.makdirs()创建
    save_path = os.path.abspath(os.path.join(os.getcwd(),"./result/weights/alexnet"))
    if not os.path.exists(save_path):
        os.makedirs(save_path)


    #初始化验证集上最好的准确率,用于筛选模型的最优参数
    best_acc = 0
    #模型训练
    for epoch in range(epochs):

        #模型训练阶段
        net.train() 
        acc_num = torch.zeros(1).to(device)
        # 创建了形状为 (1,) 的全零张量,表示只有一个元素的一维张量,
        # 用于记录训练过程中预测正确的数量
        sample_num = 0  #用于记录当前epoch中,已经计算了多少个样本

        train_bar = tqdm(train_loader,file=sys.stdout,ncols=100)
        #tqdm 函数的第一个参数需要传入一个可迭代对象（如 train_loader）,表示要对该对象进行迭代。
        # 后面的 file 参数用于指定输出文件句柄,这里将其设置为 sys.stdout,表示输出到标准输出流。
        # ncols 参数表示进度条的长度,这里设置为 100,表示进度条长度为 100 个字符。

        for data in train_bar:
            images , labels = data
            sample_num += images.shape[0] #[64,3,224,224] train_loader每次加载一个batchsize=64
            optimizer.zero_grad() #清除上次的梯度
            
            outputs = net(images.to(device)) #output_shape:[batch_size,num_class]
            """
            images的大小是 [batch_size, channels, height, width],其中 batch_size 是每个 batch 的样本数量,
            channels 是图像的通道数,height 和 width 分别是图像的高度和宽度。
            同样地,outputs的大小是 [batch_size, num_classes],其中 num_classes 是分类任务的类别数量。
            每个元素表示对应样本属于每个类别的概率分值或得分。
            """



            #将每个epoch里batch_size大小数量的images送入到cuda进行训练
            pred_class = torch.max(outputs,dim=1)[1]
            #取一批batch_size中每个样本中最大值所在的索引,torch.max()返回的是一个元组(最大值,索引)
            #预测只关心labels,而不关心具体的值,所以只取索引即可
            # 最后pred_class返回一个长度为batch_size的一维tensor
            acc_num += torch.eq(pred_class,labels.to(device)).sum()
            '''
            torch.eq(pred_class, labels.to(device)) 返回一个张量,用于比较每个预测类别索引是否
            与对应的真实类别标签相等。这里使用了 torch.eq() 函数进行逐元素比较,
            返回一个相同形状的布尔张量,其中相等的位置为 True,不等的位置为 False。
            接下来,.sum() 是对布尔张量执行求和操作。
            在 Python 中,True 对应的数值为 1,False 对应的数值为 0。
            因此,对布尔张量求和即得到了匹配的位置个数,也就是预测正确的样本数量。

            关于label.to(device)

            因为torch.eq()函数需要两个tensor类型的参数,并且这两个tensor必须在同一设备(CPU或CUDA)
            上。labels是从CPU主机上加载的数据(train_dataset是通过datasets.ImageFolder函数加载数据集后得到的
            数据类别,其中的图片和标签数据都是从硬盘读取的。然后,将train_dataset作为参数传给
            DataLoader函数,通过DataLoader实现批量读取数据,此时的数据读取在CPU上进行),而pred_class是通过net(images.to(device))
            从CUDA设备上计算得到的。因此,在使用torch.eq()时,需要将labels数据也移到CUDA设备上
            进行比较,即使用labels.to(device)将数据移动到CUDA设备上。

            '''
            loss = loss_function(outputs,labels.to(device))
            #求损失，使用之前定义的CrossEntropyLoss函数
            loss.backward()#自动求导
            optimizer.step()#梯度下降
            '''
            损失函数 loss_function 来计算模型输出 outputs 和标签数据 labels 之间的损失。
            使用交叉熵损失(CrossEntropyLoss)

            调用 loss.backward() 函数，它用于自动求取损失关于模型参数的梯度。
            通过自动求导，我们可以得到对模型参数的梯度信息，梯度表示了损失函数相对于模型参数的变化率。
            根据梯度信息，我们可以使用优化算法来更新模型参数以降低损失。

            调用 optimizer.step() 函数来执行梯度下降步骤，即更新模型参数。
            优化器（如随机梯度下降）根据梯度信息和定义的学习率等超参数来更新模型的参数，
            使模型朝着减少损失的方向前进。
            
            '''
            #打印训练准确率信息
            train_acc = acc_num.item() / sample_num
            #.desc是进度条tqdm中的成员变量，作用是描述信息
            train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format( epoch + 1 , epochs , loss )
        


        #模型验证阶段
        net.eval()
        acc_num = 0
        with torch.no_grad():#保证在这个代码块内部不会进行参数更新和梯度计算
            for val_data in validate_loader:
                val_images , val_labels = val_data
                outputs = net(val_images.to(device))
                predict_y = torch.max(outputs,dim=1)[1]
                acc_num += torch.eq(predict_y,val_labels.to(device)).sum().item()
                '''
                .sum() 操作返回的是一个标量张量（只有一个元素），
                而 .item() 函数用于从标量张量中提取出其中的数值。
                在上面的代码中，.sum().item() 的目的就是从 .sum() 返回的标量张量
                中提取出结果作为一个 Python 数值，并将其赋值给 acc_num。
                为了计算整体准确率。
                '''
            val_accurate = acc_num / val_num
            #计算整体准确率
            if val_accurate > best_acc:
                best_acc = val_accurate
                torch.save(net.state_dict(),os.path.join(save_path,"AlexNet.pth"))

            

            #在一个epoch结束后清空指标，重新计算
            train_acc = 0
            val_accurate = 0 

    print("Finished Training!")




if __name__ == '__main__':
    main()


'''
if __name__ == '__main__': 是一个常见的Python用法,它判断当前脚本是否作为主程序直接运行。
这个条件语句会在当前脚本被直接执行时为True,而在作为模块被导入时为False。
main() 是一个函数,表示主要的程序逻辑或入口点。
通常情况下,我们把主要的程序逻辑放在main() 函数中,
然后使用 if __name__ == '__main__': 来检查脚本是否直接运行,
并调用 main() 函数来执行主程序逻辑。
换句话说,当你在控制台直接运行这个脚本时,__name__ 的值会被设置为 '__main__',
于是 if __name__ == '__main__': 条件就满足了,就会执行 main() 函数。

这个用法的优点是,它可以防止在模块被导入时执行一些不必要的代码,
只有直接运行脚本时才会执行主程序逻辑。
这样可以更好地组织和管理代码,同时也方便其他模块导入并使用该脚本的函数和类等内容。

'''





