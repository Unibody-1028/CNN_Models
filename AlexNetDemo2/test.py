import os 
import json
import torch 
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from AlexNet import AlexNet

def main():
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose(
        [   transforms.Resize((224,224)),
            transforms.ToTensor(),          #转换为Tensor形式，范围为0-1
            transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
    
    #load image 
    img_path = r"sports\val\archery\3.jpg"
    assert os.path.exists(img_path),"file: '{}' does not exist".format(img_path)
    img = Image.open(img_path)

    plt.imshow(img)
    img = data_transform(img)
    #将图像的维度扩展为4维,即添加一个额外的批处理维度
    img = torch.unsqueeze(img,dim=0)

    #加载Json文件,读取class_indict
    json_path = r"sports\class_indices.json"
    assert os.path.exists(json_path),"file:'{}' does not exist.".format(json_path)

    json_file = open(json_path,'r')
    class_indict = json.load(json_file)

    #创建模型
    model = AlexNet(num_classes=5).to(device)

    #加载模型权重
    weight_path = r"result\weights\alexnet\AlexNet.pth"
    assert os.path.exists(weight_path),"file: '{}' does not exist.".format(weight_path)
    model.load_state_dict(torch.load(weight_path))
    '''
    torch.load(weight_path)函数会加载指定路径下的模型权重文件,并返回一个包含模型权重参数的字典。
    model.load_state_dict()方法将加载的权重参数应用到模型中。
    它接受一个状态字典(state dictionary)作为输入,该字典包含了模型的参数名称和对应的权重值。
    '''

    #加载完成模型权重之后直接进入评估阶段
    model.eval()
    with torch.no_grad():
            output = torch.squeeze(model(img.to(device))).cpu()
            predict = torch.softmax(output, dim=0)
            # 取分类可能性最大的类别作为模型的识别结果
            predict_cla = torch.argmax(predict).numpy()

        # 以图片的方式输出识别结果
    print_res = "class: {}   prob: {:.3}".format(class_indict[str(predict_cla)], predict[predict_cla].numpy())
    plt.title(print_res)
    for i in range(len(predict)):
        print("class: {:10}   prob: {:.3}".format(class_indict[str(i)], predict[i].numpy()))
    plt.show()




if __name__ == '__main__':
    main()
















